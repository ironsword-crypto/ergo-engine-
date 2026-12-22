//! Minimal io_uring read engine (M4 fetch programme, step 2).
//!
//! The measured choke in the fetch path is queue depth: a single
//! synchronous positioned-read stream extracts only a fraction of
//! what the NVMe shelves are rated for. This module is a small,
//! self-contained io_uring wrapper over libc — just enough ABI to
//! keep many large reads in flight at once: one ring, batch submit,
//! wait for the whole batch. It changes no bytes: a batch read
//! fills exactly the requested ranges, or reports an error the
//! caller can fall back from (the store's O_DIRECT / buffered
//! paths remain the fallback at every call site). No SQPOLL (needs
//! privilege), no IOPOLL (filesystem support varies); plain
//! GETEVENTS waits.
//!
//! Safety shape: the only unsafe is the ring bookkeeping itself
//! (mmap'd kernel-shared rings, SQE field writes at ABI offsets,
//! and the caller-buffer pointers in `BatchReq`). Callers must
//! keep every request buffer alive and unaliased until
//! `read_batch` returns — the same contract `read_exact_at`
//! offers, widened to a batch. The ring is not internally
//! synchronised; share it behind a mutex.

use std::io;
use std::os::unix::io::RawFd;
use std::ptr;
use std::sync::atomic::{fence, Ordering};

// Stable kernel ABI numbers (io_uring has been stable since 5.1).
const SYS_IO_URING_SETUP: i64 = 425;
const SYS_IO_URING_ENTER: i64 = 426;
const SYS_IO_URING_REGISTER: i64 = 427;

const IORING_OP_READ: u8 = 22;
const IORING_ENTER_GETEVENTS: u32 = 1;
const IORING_REGISTER_FILES: u32 = 2;
const IORING_FEAT_SINGLE_MMAP: u32 = 1;
const IOSQE_FIXED_FILE: u8 = 1;

const IORING_OFF_SQ_RING: i64 = 0;
const IORING_OFF_CQ_RING: i64 = 0x800_0000;
const IORING_OFF_SQES: i64 = 0x1000_0000;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: i32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const SQE_SIZE: usize = 64;
const CQE_SIZE: usize = 16;

/// One read in a batch. `buf` must stay valid and unaliased until
/// the batch returns. On completion `res` holds the full byte
/// count or a negative errno.
pub struct BatchReq {
    pub fd: RawFd,
    pub fixed_index: Option<u32>,
    pub off: u64,
    pub buf: *mut u8,
    pub len: u32,
    pub res: i32,
}

// The caller contract above makes a batch safe to submit from the
// thread that owns the buffers.
unsafe impl Send for BatchReq {}

pub struct Ring {
    fd: RawFd,
    sq_ring: *mut u8,
    sq_ring_len: usize,
    cq_ring: *mut u8,
    cq_ring_len: usize,
    sqes: *mut u8,
    sqes_len: usize,
    sq_head: *mut u32,
    sq_tail: *mut u32,
    sq_mask: u32,
    sq_entries: u32,
    sq_array: *mut u32,
    cq_head: *mut u32,
    cq_tail: *mut u32,
    cq_mask: u32,
    cqes: *mut IoUringCqe,
    /// Local mirror of the SQ tail we have published.
    tail_local: u32,
}

unsafe impl Send for Ring {}

fn sys_setup(entries: u32, params: &mut IoUringParams) -> io::Result<RawFd> {
    let rc = unsafe { libc::syscall(SYS_IO_URING_SETUP, entries, params as *mut IoUringParams) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc as RawFd)
    }
}

fn sys_enter(fd: RawFd, to_submit: u32, min_complete: u32, flags: u32) -> io::Result<u32> {
    let rc = unsafe {
        libc::syscall(
            SYS_IO_URING_ENTER,
            fd,
            to_submit,
            min_complete,
            flags,
            ptr::null::<libc::sigset_t>(),
            0usize,
        )
    };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc as u32)
    }
}

fn sys_register(fd: RawFd, opcode: u32, arg: *const u8, nr: u32) -> io::Result<()> {
    let rc = unsafe { libc::syscall(SYS_IO_URING_REGISTER, fd, opcode, arg, nr) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn mmap_ring(fd: RawFd, len: usize, offset: i64) -> io::Result<*mut u8> {
    let p = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_POPULATE,
            fd,
            offset,
        )
    };
    if p == libc::MAP_FAILED {
        Err(io::Error::last_os_error())
    } else {
        Ok(p as *mut u8)
    }
}

impl Ring {
    /// Create a ring with room for `entries` submissions in flight.
    pub fn new(entries: u32) -> io::Result<Ring> {
        let mut params = IoUringParams::default();
        let fd = sys_setup(entries, &mut params)?;
        let sq_entries = params.sq_entries;
        let cq_entries = params.cq_entries;
        let sq_off = params.sq_off;
        let cq_off = params.cq_off;

        let sq_ring_len = (sq_off.array as usize) + (sq_entries as usize) * 4;
        let cq_ring_len = (cq_off.cqes as usize) + (cq_entries as usize) * CQE_SIZE;
        let single = params.features & IORING_FEAT_SINGLE_MMAP != 0;

        let (sq_ring, cq_ring, sq_map_len) = if single {
            let len = sq_ring_len.max(cq_ring_len);
            match mmap_ring(fd, len, IORING_OFF_SQ_RING) {
                Ok(p) => (p, p, len),
                Err(e) => {
                    unsafe { libc::close(fd) };
                    return Err(e);
                }
            }
        } else {
            let sq = match mmap_ring(fd, sq_ring_len, IORING_OFF_SQ_RING) {
                Ok(p) => p,
                Err(e) => {
                    unsafe { libc::close(fd) };
                    return Err(e);
                }
            };
            match mmap_ring(fd, cq_ring_len, IORING_OFF_CQ_RING) {
                Ok(p) => (sq, p, sq_ring_len),
                Err(e) => {
                    unsafe {
                        libc::munmap(sq as *mut libc::c_void, sq_ring_len);
                        libc::close(fd);
                    }
                    return Err(e);
                }
            }
        };
        let sqes_len = (sq_entries as usize) * SQE_SIZE;
        let sqes = match mmap_ring(fd, sqes_len, IORING_OFF_SQES) {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    libc::munmap(sq_ring as *mut libc::c_void, sq_ring_len);
                    if cq_ring != sq_ring {
                        libc::munmap(cq_ring as *mut libc::c_void, cq_ring_len);
                    }
                    libc::close(fd);
                }
                return Err(e);
            }
        };
        Ok(Ring {
            fd,
            sq_ring,
            sq_ring_len: sq_map_len,
            cq_ring,
            cq_ring_len,
            sqes,
            sqes_len,
            sq_head: unsafe { sq_ring.add(sq_off.head as usize) as *mut u32 },
            sq_tail: unsafe { sq_ring.add(sq_off.tail as usize) as *mut u32 },
            sq_mask: unsafe { *(sq_ring.add(sq_off.ring_mask as usize) as *const u32) },
            sq_entries,
            sq_array: unsafe { sq_ring.add(sq_off.array as usize) as *mut u32 },
            cq_head: unsafe { cq_ring.add(cq_off.head as usize) as *mut u32 },
            cq_tail: unsafe { cq_ring.add(cq_off.tail as usize) as *mut u32 },
            cq_mask: unsafe { *(cq_ring.add(cq_off.ring_mask as usize) as *const u32) },
            cqes: unsafe { cq_ring.add(cq_off.cqes as usize) as *mut IoUringCqe },
            tail_local: 0,
        })
    }

    /// Register open files for fixed-file operations. (Kept for
    /// the fetch bench's fixed-file variant; the engine path uses
    /// plain fds.)
    #[allow(dead_code)]
    pub fn register_files(&mut self, fds: &[RawFd]) -> io::Result<()> {
        sys_register(
            self.fd,
            IORING_REGISTER_FILES,
            fds.as_ptr() as *const u8,
            fds.len() as u32,
        )
    }

    /// Write the SQE for `req` (adjusted by `done` bytes already
    /// read) into the slot for ring position `tail`, tagged with
    /// `user_data`.
    fn prep_read(&self, tail: u32, req: &BatchReq, done: u32, user_data: u64) {
        let slot = tail & self.sq_mask;
        let sqe = unsafe { self.sqes.add(slot as usize * SQE_SIZE) };
        unsafe {
            ptr::write_bytes(sqe, 0, SQE_SIZE);
            *sqe = IORING_OP_READ;
            if req.fixed_index.is_some() {
                *sqe.add(1) = IOSQE_FIXED_FILE;
            }
            let fd_field = req.fixed_index.map(|i| i as i32).unwrap_or(req.fd);
            ptr::write_unaligned(sqe.add(4) as *mut i32, fd_field);
            ptr::write_unaligned(sqe.add(8) as *mut u64, req.off + done as u64);
            ptr::write_unaligned(sqe.add(16) as *mut u64, req.buf.add(done as usize) as u64);
            ptr::write_unaligned(sqe.add(24) as *mut u32, req.len - done);
            ptr::write_unaligned(sqe.add(32) as *mut u64, user_data);
            ptr::write_volatile(self.sq_array.add(slot as usize), slot);
        }
    }

    /// Submit a batch of reads and wait until every one settles.
    /// Partial reads are resubmitted for their remainder. A request
    /// that errors (or hits EOF before its range fills) records
    /// the negative errno in its `res`, and the batch returns Err
    /// once all requests have settled.
    pub fn read_batch(&mut self, reqs: &mut [BatchReq]) -> io::Result<()> {
        let mut first_err: Option<io::Error> = None;
        let mut start = 0usize;
        while start < reqs.len() {
            let chunk = (reqs.len() - start).min(self.sq_entries as usize);
            self.read_chunk(&mut reqs[start..start + chunk], &mut first_err)?;
            start += chunk;
        }
        first_err.map_or(Ok(()), Err)
    }

    fn read_chunk(
        &mut self,
        reqs: &mut [BatchReq],
        first_err: &mut Option<io::Error>,
    ) -> io::Result<()> {
        let n = reqs.len();
        #[derive(Clone, Copy, PartialEq)]
        enum St {
            Pending,
            InFlight,
            Done,
        }
        let mut state = vec![St::Pending; n];
        let mut done_bytes = vec![0u32; n];
        let mut remaining = n;
        let mut unsubmitted = 0u32; // SQEs written, not yet flushed by an enter

        while remaining > 0 {
            // Submit every pending request that fits in the ring.
            for i in 0..n {
                if state[i] != St::Pending {
                    continue;
                }
                let head = unsafe { ptr::read_volatile(self.sq_head) };
                if self.tail_local.wrapping_sub(head) >= self.sq_entries {
                    break; // ring full — completions will free slots
                }
                self.prep_read(self.tail_local, &reqs[i], done_bytes[i], i as u64);
                self.tail_local = self.tail_local.wrapping_add(1);
                unsubmitted += 1;
                state[i] = St::InFlight;
            }
            // Publish the SQ tail and wait for >= 1 completion.
            fence(Ordering::SeqCst);
            unsafe { ptr::write_volatile(self.sq_tail, self.tail_local) };
            match sys_enter(self.fd, unsubmitted, 1, IORING_ENTER_GETEVENTS) {
                Ok(_) => {}
                Err(e) if e.raw_os_error() == Some(libc::EINTR) => {
                    unsubmitted = 0;
                    continue;
                }
                Err(e) => return Err(e),
            }
            unsubmitted = 0;
            // Drain all available completions.
            loop {
                let head = unsafe { ptr::read_volatile(self.cq_head) };
                let tail = unsafe { ptr::read_volatile(self.cq_tail) };
                if head == tail {
                    break;
                }
                let cqe = unsafe { *self.cqes.add((head & self.cq_mask) as usize) };
                unsafe { ptr::write_volatile(self.cq_head, head.wrapping_add(1)) };
                let i = cqe.user_data as usize;
                if i >= n || state[i] != St::InFlight {
                    continue; // cannot happen in this design; stay safe
                }
                let res = cqe.res;
                if res < 0 {
                    reqs[i].res = res;
                    state[i] = St::Done;
                    remaining -= 1;
                    if first_err.is_none() {
                        *first_err = Some(io::Error::from_raw_os_error(-res));
                    }
                } else if res == 0 {
                    // EOF before the range filled.
                    reqs[i].res = -libc::EIO;
                    state[i] = St::Done;
                    remaining -= 1;
                    if first_err.is_none() {
                        *first_err = Some(io::Error::from_raw_os_error(libc::EIO));
                    }
                } else {
                    done_bytes[i] += res as u32;
                    if done_bytes[i] >= reqs[i].len {
                        reqs[i].res = reqs[i].len as i32;
                        state[i] = St::Done;
                        remaining -= 1;
                    } else {
                        state[i] = St::Pending; // resubmit the remainder
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.sqes as *mut libc::c_void, self.sqes_len);
            libc::munmap(self.sq_ring as *mut libc::c_void, self.sq_ring_len);
            if self.cq_ring != self.sq_ring {
                libc::munmap(self.cq_ring as *mut libc::c_void, self.cq_ring_len);
            }
            libc::close(self.fd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::io::AsRawFd;

    /// A batch read through the ring must return exactly the bytes
    /// a plain positioned read returns, including unaligned and
    /// odd-sized ranges. Skips (does not fail) where io_uring is
    /// unavailable in the test environment — the desktop bench is
    /// the availability proof.
    #[test]
    fn batch_reads_match_plain() {
        let mut ring = match Ring::new(64) {
            Ok(r) => r,
            Err(_) => return,
        };
        let dir = std::env::current_dir().unwrap().join("target");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test-uring.bin");
        let n = 300_001usize;
        let data: Vec<u8> = (0..n).map(|i| ((i * 31 + 7) % 253) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        let ranges: [(u64, usize); 5] = [(0, 65536), (13, 5000), (999, 1), (4096, 4096), (250_000, 50_001)];
        let mut bufs: Vec<Vec<u8>> = ranges.iter().map(|&(_, len)| vec![0u8; len]).collect();
        let mut reqs: Vec<BatchReq> = bufs
            .iter_mut()
            .zip(ranges.iter())
            .map(|(buf, &(off, len))| BatchReq {
                fd: file.as_raw_fd(),
                fixed_index: None,
                off,
                buf: buf.as_mut_ptr(),
                len: len as u32,
                res: 0,
            })
            .collect();
        ring.read_batch(&mut reqs).expect("batch read");
        for (k, &(off, len)) in ranges.iter().enumerate() {
            assert_eq!(reqs[k].res, len as i32, "range {k} res");
            assert_eq!(bufs[k], data[off as usize..off as usize + len], "range {k}");
        }
        std::fs::remove_file(&path).ok();
    }
}

//! A small persistent thread pool tuned for many short parallel jobs per token.
//!
//! The calling thread takes part as worker 0. Workers spin briefly between jobs
//! (decode issues hundreds of short jobs per token) and then park on a condvar,
//! so an idle engine uses no CPU. Threads ask macOS for the user-interactive QoS
//! class, which makes the scheduler prefer the performance cores.

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type Job = dyn Fn(usize, usize) + Sync;

/// Default time a worker spins before parking. Long enough to bridge the gap
/// between the ops of one token, short enough not to burn power when idle.
/// (A fanless MacBook Air throttles under sustained load, so wasted spinning
/// costs real speed.) Override with OPENLLM_SPIN_US.
const DEFAULT_SPIN_US: u64 = 500;

fn spin_duration() -> Duration {
    let us = std::env::var("OPENLLM_SPIN_US").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_SPIN_US);
    Duration::from_micros(us)
}

struct Shared {
    /// Written only by the owner while no job is running; read by workers after
    /// they observe a new generation (Acquire), so access never races.
    job: UnsafeCell<Option<*const Job>>,
    generation: AtomicU64,
    remaining: AtomicUsize,
    sleeping: AtomicUsize,
    panicked: AtomicBool,
    shutdown: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
    n_threads: usize,
    spin: Duration,
}

// SAFETY: see the field comments on `job`; everything else is atomics or std sync types.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct ThreadPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    /// Serializes `run` calls from different threads.
    run_lock: Mutex<()>,
}

/// Number of performance cores (hw.perflevel0.physicalcpu), falling back to all cores.
pub fn performance_cores() -> usize {
    sysctl_usize("hw.perflevel0.physicalcpu")
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(4)
        .max(1)
}

/// Number of efficiency cores (hw.perflevel1.physicalcpu), 0 if unknown.
pub fn efficiency_cores() -> usize {
    sysctl_usize("hw.perflevel1.physicalcpu").unwrap_or(0)
}

/// Default worker count, tuned on an M5 (4P + 6E): decode is memory-bandwidth
/// bound and gains from a few efficiency cores, but using all of them makes the
/// slowest core the bottleneck. All P-cores plus half the E-cores measured best.
pub fn default_threads() -> usize {
    (performance_cores() + efficiency_cores() / 2).clamp(1, 32)
}

pub fn physical_memory() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        sysctl_usize("hw.memsize")
    }
    #[cfg(not(target_os = "macos"))]
    {
        // SAFETY: plain libc queries with no pointers.
        let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
        if pages <= 0 || size <= 0 { None } else { (pages as usize).checked_mul(size as usize) }
    }
}

#[cfg(target_os = "macos")]
fn sysctl_usize(name: &str) -> Option<usize> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: valid NUL-terminated name, output buffer of `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(cname.as_ptr(), &mut v as *mut u64 as *mut libc::c_void, &mut len, std::ptr::null_mut(), 0)
    };
    if rc != 0 {
        return None;
    }
    // Some sysctls are 32-bit.
    Some(if len == 4 { (v & 0xffff_ffff) as usize } else { v as usize })
}

/// Other platforms (Linux builds for development and CI): no per-cluster core counts.
#[cfg(not(target_os = "macos"))]
fn sysctl_usize(_name: &str) -> Option<usize> {
    None
}

fn set_interactive_qos() {
    #[cfg(target_os = "macos")]
    // SAFETY: plain FFI call on the current thread.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> ThreadPool {
        let n_threads = n_threads.max(1);
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(None),
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            n_threads,
            spin: spin_duration(),
        });
        set_interactive_qos();
        let handles = (1..n_threads)
            .map(|idx| {
                let s = shared.clone();
                std::thread::Builder::new()
                    .name(format!("openllm-worker-{idx}"))
                    .spawn(move || worker(s, idx))
                    .expect("failed to spawn worker thread")
            })
            .collect();
        ThreadPool { shared, handles, run_lock: Mutex::new(()) }
    }

    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// Run `f(thread_index, n_threads)` on every thread and wait for all to finish.
    pub fn run(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        let n = self.shared.n_threads;
        if n == 1 {
            f(0, 1);
            return;
        }
        let _guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let s = &*self.shared;
        // SAFETY: no job is in flight (previous `run` waited for remaining == 0),
        // so no worker reads `job` now. The pointer's lifetime is erased, but this
        // function does not return until every worker has finished with it.
        unsafe {
            let erased: &'static Job = std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), &'static Job>(f);
            *s.job.get() = Some(erased as *const Job);
        }
        s.remaining.store(n - 1, Ordering::SeqCst);
        s.generation.fetch_add(1, Ordering::SeqCst);
        if s.sleeping.load(Ordering::SeqCst) > 0 {
            let _l = s.lock.lock().unwrap_or_else(|e| e.into_inner());
            s.cv.notify_all();
        }

        let main_result = catch_unwind(AssertUnwindSafe(|| f(0, n)));

        let mut spins = 0u32;
        while s.remaining.load(Ordering::Acquire) != 0 {
            spins += 1;
            if spins < 1 << 16 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        // SAFETY: all workers are done with the job.
        unsafe {
            *s.job.get() = None;
        }
        if let Err(p) = main_result {
            std::panic::resume_unwind(p);
        }
        if s.panicked.swap(false, Ordering::SeqCst) {
            panic!("a worker thread panicked during a parallel job");
        }
    }
}

fn worker(s: Arc<Shared>, idx: usize) {
    set_interactive_qos();
    let mut seen = 0u64;
    loop {
        // Wait for a new generation: spin first, then park.
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            let g = s.generation.load(Ordering::Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if s.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins & 255 == 0 && start.elapsed() > s.spin {
                let guard = s.lock.lock().unwrap_or_else(|e| e.into_inner());
                s.sleeping.fetch_add(1, Ordering::SeqCst);
                let mut guard = guard;
                while s.generation.load(Ordering::SeqCst) == seen && !s.shutdown.load(Ordering::SeqCst) {
                    guard = s.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                s.sleeping.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
                if s.shutdown.load(Ordering::SeqCst) {
                    return;
                }
                continue;
            }
            std::hint::spin_loop();
        }

        // SAFETY: the owner wrote `job` before bumping the generation we just
        // observed with Acquire, and keeps it alive until `remaining` hits 0.
        let job = unsafe { *s.job.get() };
        if let Some(job) = job {
            let f = unsafe { &*job };
            if catch_unwind(AssertUnwindSafe(|| f(idx, s.n_threads))).is_err() {
                s.panicked.store(true, Ordering::SeqCst);
            }
        }
        s.remaining.fetch_sub(1, Ordering::Release);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _l = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Hands out work items `0..n` in chunks to whichever thread asks next.
pub struct WorkQueue {
    next: AtomicUsize,
    n: usize,
    chunk: usize,
}

impl WorkQueue {
    pub fn new(n: usize, chunk: usize) -> Self {
        WorkQueue { next: AtomicUsize::new(0), n, chunk: chunk.max(1) }
    }
    #[inline]
    pub fn next(&self) -> Option<std::ops::Range<usize>> {
        let start = self.next.fetch_add(self.chunk, Ordering::Relaxed);
        if start >= self.n { None } else { Some(start..(start + self.chunk).min(self.n)) }
    }
}

/// A raw pointer that may be shared across threads. Users must guarantee that
/// concurrent writes go to disjoint indices.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
impl<T> SyncPtr<T> {
    #[inline]
    pub fn get(&self) -> *mut T {
        self.0
    }
}
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_index_once() {
        let pool = ThreadPool::new(4);
        for _ in 0..1000 {
            let hits = AtomicUsize::new(0);
            let q = WorkQueue::new(1000, 7);
            pool.run(&|_, _| {
                while let Some(r) = q.next() {
                    hits.fetch_add(r.len(), Ordering::Relaxed);
                }
            });
            assert_eq!(hits.load(Ordering::Relaxed), 1000);
        }
    }

    #[test]
    fn survives_idle_parking() {
        let pool = ThreadPool::new(3);
        let c = AtomicUsize::new(0);
        pool.run(&|_, _| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        std::thread::sleep(Duration::from_millis(20)); // workers park
        pool.run(&|_, _| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(c.load(Ordering::Relaxed), 6);
    }
}

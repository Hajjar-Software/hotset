//! Operating-system calls the probes need: memory and disk size, direct
//! reads, and whether a directory lives in RAM.

use std::fs::File;
use std::io;
use std::path::Path;

/// Direct reads need buffers, offsets and lengths aligned to the sector
/// size; 4096 covers every sector size in use.
pub const ALIGN: usize = 4096;

/// Reads `buf.len()` bytes at `offset`.
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < buf.len() {
            let n = std::os::windows::fs::FileExt::seek_read(
                file,
                &mut buf[done..],
                offset + done as u64,
            )?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
}

/// Opens `path` for reads that bypass the page cache.
pub fn open_direct(path: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
    }
    #[cfg(target_os = "macos")]
    {
        let file = File::open(path)?;
        no_cache(&file)?;
        Ok(file)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = path;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "direct reads are implemented for Linux, macOS and Windows",
        ))
    }
}

/// Keeps reads and writes through `file` out of the cache.
#[cfg(target_os = "macos")]
pub fn no_cache(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: the descriptor is open for the lifetime of `file`; F_NOCACHE
    // takes an int argument.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Installed RAM in bytes.
pub fn ram_bytes() -> io::Result<u64> {
    #[cfg(target_os = "linux")]
    {
        meminfo("MemTotal")
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()?;
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .map_err(|_| io::Error::other("sysctl hw.memsize gave no number"))
    }
    #[cfg(windows)]
    {
        memory_status().map(|s| s.ullTotalPhys)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// Memory this process can still fill without the OS paging: available
/// RAM, capped on Linux by the whole memory limit of the process's cgroup.
/// Unsupported on other systems than Linux, macOS and Windows.
// shortcut: under a cgroup the whole limit counts, what other processes in
// it use is not subtracted; read memory.current if that misleads.
pub fn usable_memory() -> io::Result<u64> {
    #[cfg(target_os = "linux")]
    {
        let available = meminfo("MemAvailable")?;
        Ok(cgroup_limit().map_or(available, |limit| limit.min(available)))
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("vm_stat").output()?;
        vm_stat_available(&String::from_utf8_lossy(&out.stdout))
            .ok_or_else(|| io::Error::other("vm_stat gave no page counts"))
    }
    #[cfg(windows)]
    {
        memory_status().map(|s| s.ullAvailPhys)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// Free and inactive pages in `vm_stat` output, in bytes: what macOS hands
/// out without paging, counted as psutil counts available memory.
#[cfg(any(target_os = "macos", test))]
fn vm_stat_available(text: &str) -> Option<u64> {
    let page: u64 = text
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |key: &str| -> Option<u64> {
        text.lines()
            .find_map(|l| l.strip_prefix(key))?
            .trim()
            .trim_end_matches('.')
            .parse()
            .ok()
    };
    Some((pages("Pages free:")? + pages("Pages inactive:")?) * page)
}

/// The bytes of `key` in /proc/meminfo.
#[cfg(target_os = "linux")]
fn meminfo(key: &str) -> io::Result<u64> {
    std::fs::read_to_string("/proc/meminfo")?
        .lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))
        .and_then(|v| v.trim().strip_suffix("kB"))
        .and_then(|kb| kb.trim().parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .ok_or_else(|| io::Error::other(format!("no {key} in /proc/meminfo")))
}

/// The cgroup v2 memory limit of this process, `None` without one.
// shortcut: reads the process's own cgroup only, not limits set on its
// parents; walk up the hierarchy if a nested limit turns up in practice.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?;
    let max = std::fs::read_to_string(format!("/sys/fs/cgroup{path}/memory.max")).ok()?;
    // "max" means no limit.
    max.trim().parse().ok()
}

#[cfg(windows)]
fn memory_status() -> io::Result<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(size_of::<MEMORYSTATUSEX>()).expect("64 bytes"),
        ..Default::default()
    };
    // SAFETY: `status` is a writable MEMORYSTATUSEX with its length set, as
    // the call requires.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(status)
}

/// Size in bytes of the filesystem holding `dir`.
pub fn disk_bytes(dir: &Path) -> io::Result<u64> {
    #[cfg(unix)]
    {
        let path = c_path(dir)?;
        // SAFETY: statvfs is plain old data, valid when zeroed.
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `path` is NUL-terminated and `stat` is writable.
        if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
            return Err(io::Error::last_os_error());
        }
        #[allow(clippy::useless_conversion, reason = "field widths differ by OS")]
        Ok(u64::from(stat.f_blocks) * u64::from(stat.f_frsize))
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let path = wide(dir.as_os_str());
        let (mut free_to_caller, mut total, mut free) = (0, 0, 0);
        // SAFETY: `path` is NUL-terminated; the outputs are writable u64s.
        let ok = unsafe {
            GetDiskFreeSpaceExW(path.as_ptr(), &mut free_to_caller, &mut total, &mut free)
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(total)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = dir;
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// Why `dir` is on a filesystem kept in RAM, if the OS says it is.
pub fn ram_filesystem(dir: &Path) -> io::Result<Option<&'static str>> {
    #[cfg(target_os = "linux")]
    {
        const TMPFS_MAGIC: u32 = 0x0102_1994;
        const RAMFS_MAGIC: u32 = 0x8584_58f6;
        let path = c_path(dir)?;
        // SAFETY: statfs is plain old data, valid when zeroed.
        let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
        // SAFETY: `path` is NUL-terminated and `stat` is writable.
        if unsafe { libc::statfs(path.as_ptr(), &mut stat) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // Magic numbers fit in 32 bits; f_type is signed on some targets.
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        Ok(match stat.f_type as u32 {
            TMPFS_MAGIC => Some("tmpfs"),
            RAMFS_MAGIC => Some("ramfs"),
            _ => None,
        })
    }
    #[cfg(target_os = "macos")]
    {
        let path = c_path(dir)?;
        // SAFETY: statfs is plain old data, valid when zeroed.
        let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
        // SAFETY: `path` is NUL-terminated and `stat` is writable.
        if unsafe { libc::statfs(path.as_ptr(), &mut stat) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the kernel NUL-terminates f_fstypename.
        let kind = unsafe { std::ffi::CStr::from_ptr(stat.f_fstypename.as_ptr()) };
        Ok((kind.to_bytes() == b"tmpfs").then_some("tmpfs"))
    }
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        use windows_sys::Win32::Storage::FileSystem::GetDriveTypeW;
        const DRIVE_RAMDISK: u32 = 6;
        let dir = std::fs::canonicalize(dir)?;
        let Some(Component::Prefix(prefix)) = dir.components().next() else {
            return Ok(None);
        };
        let (Prefix::Disk(letter) | Prefix::VerbatimDisk(letter)) = prefix.kind() else {
            return Ok(None);
        };
        let root = wide(format!("{}:\\", char::from(letter)).as_ref());
        // SAFETY: `root` is a NUL-terminated drive root.
        let kind = unsafe { GetDriveTypeW(root.as_ptr()) };
        Ok((kind == DRIVE_RAMDISK).then_some("RAM disk drive"))
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = dir;
        Ok(None)
    }
}

#[cfg(unix)]
fn c_path(path: &Path) -> io::Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))
}

/// `s` as a NUL-terminated UTF-16 string.
#[cfg(windows)]
fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    s.encode_wide().chain(Some(0)).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn vm_stat_free_and_inactive_pages_count_as_available() {
        let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                    Pages free:                               12000.\n\
                    Pages active:                            400000.\n\
                    Pages inactive:                           38000.\n\
                    Pages speculative:                          900.\n";
        assert_eq!(super::vm_stat_available(text), Some(50_000 * 16384));
        assert_eq!(super::vm_stat_available("Pages free: 1."), None);
    }

    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    #[test]
    fn usable_memory_is_some_of_the_installed_ram() {
        let usable = super::usable_memory().unwrap();
        assert!(usable > 0 && usable <= super::ram_bytes().unwrap());
    }
}

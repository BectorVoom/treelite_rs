//! Per-backend `Client` construction with a typed device-absence skip
//! (D-05, RESEARCH Pattern 2).
//!
//! In cubecl 0.11, [`cubecl::Device`] probes hardware availability up front
//! (`Device::cpu()`, `Device::rocm(0)`, `Device::cuda(0)`,
//! `Device::wgpu(WgpuDeviceKind::default())`) and returns
//! `Result<Device, cubecl::device::DeviceUnavailable>` without panicking when
//! the driver or adapter is absent, then hands back a runtime-erased
//! [`cubecl::client::Client`] via [`Device::client`].
//!
//! Each backend implements [`CubeclBackend`], mapping an absent device directly
//! to [`CubeclError::DeviceUnavailable`] (a SKIP, NEVER a silent CPU fallback)
//! and wrapping `Device::client()` in [`std::panic::catch_unwind`] so any
//! lazy server-init panic is classified into either `DeviceUnavailable` (when
//! matching a known absence signature) or [`CubeclError::ClientInit`] (for
//! genuine driver/OOM/assertion faults).

use crate::CubeclError;
use cubecl::client::Client;

/// Backend selector trait mapping a cubecl runtime marker (`CpuRuntime`,
/// `HipRuntime`, `CudaRuntime`, `WgpuRuntime`) to its [`cubecl::Device`]
/// probe and static backend name.
pub trait CubeclBackend: 'static {
    /// Static feature/backend tag (`"cpu"`, `"rocm"`, `"cuda"`, `"wgpu"`).
    const BACKEND: &'static str;

    /// Probe and resolve the default device for this backend.
    fn device() -> Result<cubecl::Device, cubecl::device::DeviceUnavailable>;
}

impl CubeclBackend for cubecl::cpu::CpuRuntime {
    const BACKEND: &'static str = "cpu";

    fn device() -> Result<cubecl::Device, cubecl::device::DeviceUnavailable> {
        cubecl::Device::cpu()
    }
}

#[cfg(feature = "rocm")]
impl CubeclBackend for cubecl::hip::HipRuntime {
    const BACKEND: &'static str = "rocm";

    fn device() -> Result<cubecl::Device, cubecl::device::DeviceUnavailable> {
        cubecl::Device::rocm(0)
    }
}

#[cfg(feature = "cuda")]
impl CubeclBackend for cubecl::cuda::CudaRuntime {
    const BACKEND: &'static str = "cuda";

    fn device() -> Result<cubecl::Device, cubecl::device::DeviceUnavailable> {
        cubecl::Device::cuda(0)
    }
}

#[cfg(feature = "wgpu")]
impl CubeclBackend for cubecl::wgpu::WgpuRuntime {
    const BACKEND: &'static str = "wgpu";

    fn device() -> Result<cubecl::Device, cubecl::device::DeviceUnavailable> {
        cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::default())
    }
}

/// Generic per-backend client constructor: probes [`CubeclBackend::device`] and
/// builds its [`Client`], mapping a missing device to
/// [`CubeclError::DeviceUnavailable`] rather than a panic crossing the call
/// boundary.
///
/// `backend` is the static feature tag carried into the error (`"rocm"` /
/// `"cuda"` / `"wgpu"` / `"cpu"`) so the caller knows which backend skipped.
pub fn client<R: CubeclBackend>(backend: &'static str) -> Result<Client, CubeclError> {
    let dev = R::device().map_err(|_| CubeclError::DeviceUnavailable { backend })?;
    // `Client` is not `UnwindSafe` in general; construction only touches a
    // freshly-resolved device, so asserting unwind-safety here is sound.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dev.client()))
        .map_err(|payload| classify_client_panic(backend, payload))
}

/// Substrings that identify a *device-absent* construction panic (WR-01).
///
/// Even though cubecl 0.11's `Device::{rocm,cuda,wgpu}` enumerates devices
/// before `dev.client()`, lazy server initialization can still unwind if an
/// enumerated adapter disappears or refuses acquisition. Matching remains
/// conservative: any other panic is preserved as [`CubeclError::ClientInit`].
const DEVICE_ABSENT_SIGNATURES: &[&str] = &[
    // cubecl/HIP/CUDA dlopen or runtime-unavailable messages.
    "unable to dynamically load",
    "hip runtime is unavailable",
    "unable to acquire wgpu device",
    // generic "no device / no adapter present" phrasings across backends.
    "no device available",
    "no available device",
    "no compatible adapter",
    "no suitable adapter",
    "failed to find an appropriate adapter",
    "no devices found",
];

/// Classify a trapped client-construction panic payload (WR-01).
fn classify_client_panic(
    backend: &'static str,
    payload: Box<dyn std::any::Any + Send>,
) -> CubeclError {
    let msg = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied());
    match msg {
        Some(m) => {
            let lower = m.to_ascii_lowercase();
            if DEVICE_ABSENT_SIGNATURES
                .iter()
                .any(|sig| lower.contains(sig))
            {
                CubeclError::DeviceUnavailable { backend }
            } else {
                CubeclError::ClientInit {
                    backend,
                    detail: m.to_string(),
                }
            }
        }
        None => CubeclError::ClientInit {
            backend,
            detail: "<non-string panic payload>".to_string(),
        },
    }
}

/// CPU client. Always available when `cubecl/cpu` is linked.
pub fn cpu_client() -> Client {
    cubecl::Device::Cpu(Default::default()).client()
}

/// ROCm (AMD HIP) client. Returns [`CubeclError::DeviceUnavailable`] when no
/// HIP device is present (the typed skip, D-05). Behind the `rocm` cargo
/// feature, which forwards to `cubecl/rocm` → `cubecl/hip`.
#[cfg(feature = "rocm")]
pub fn rocm_client() -> Result<Client, CubeclError> {
    client::<cubecl::hip::HipRuntime>("rocm")
}

/// CUDA client. Returns [`CubeclError::DeviceUnavailable`] when no CUDA device
/// is present (the typed skip, D-05). Behind the `cuda` cargo feature.
#[cfg(feature = "cuda")]
pub fn cuda_client() -> Result<Client, CubeclError> {
    client::<cubecl::cuda::CudaRuntime>("cuda")
}

/// wgpu client. Returns [`CubeclError::DeviceUnavailable`] when no compatible
/// adapter is present (the typed skip, D-05). Behind the `wgpu` cargo feature.
#[cfg(feature = "wgpu")]
pub fn wgpu_client() -> Result<Client, CubeclError> {
    client::<cubecl::wgpu::WgpuRuntime>("wgpu")
}

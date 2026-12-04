//! The two native libraries, opened by explicit path. No plugin lookup, no
//! implicit fallback. The runtime must be linked to the *same* operator
//! library instance the host opened; anything else is an ABI mismatch.

use std::ffi::{c_int, c_void, CStr};
use std::path::{Path, PathBuf};

use libloading::Library;
use venturi_sys::{
    FnBlocksAbi, FnBlocksArch, FnHostAbi, FnHostArch, FnHostError, FnHostExpF32, FnQwenAbi,
    FnQwenArch, FnQwenCreate, FnQwenDestroy, FnQwenError, FnQwenForward, FnQwenGenerate,
    FnQwenInfo, FnQwenLinearPlanInfo, FnQwenOpsIdentity, FnQwenParallelInfo, FnQwenRequiredOpsAbi, FnQwenReset,
    FnQwenSession, FnQwenSessionDestroy, FnQwenSizes, FnQwenTimings, VRLayer, VRMatrix, VRSpan,
    VRConfig, VENTURI_HOST_ABI, VENTURI_OPS_ABI, VENTURI_QWEN_ABI,
};

use crate::cuda::Cuda;
use crate::qwen::weights::f32_bytes;
use crate::{Error, Result};

macro_rules! symbol {
    ($library:expr, $name:literal, $ty:ty) => {
        *$library
            .get::<$ty>(concat!($name, "\0").as_bytes())
            .map_err(|_| Error::abi(concat!($name, " export absent; rebuild explicitly")))?
    };
}

/// One explicit Qwen DSO and its concrete operator dependency.
pub struct QwenRuntime {
    pub ops_path: PathBuf,
    pub qwen_path: PathBuf,
    pub architecture: i32,
    pub blocks_abi: FnBlocksAbi,
    pub(crate) create: FnQwenCreate,
    pub(crate) destroy: FnQwenDestroy,
    pub(crate) session: FnQwenSession,
    pub(crate) session_destroy: FnQwenSessionDestroy,
    pub(crate) generate: FnQwenGenerate,
    pub(crate) forward: FnQwenForward,
    pub(crate) info: FnQwenInfo,
    linear_plan_info: FnQwenLinearPlanInfo,
    pub(crate) parallel_info: FnQwenParallelInfo,
    pub(crate) timings: FnQwenTimings,
    pub(crate) reset: FnQwenReset,
    error: FnQwenError,
    // Declared last so both libraries are closed after every field above.
    // They are never read; dropping them is what matters.
    #[allow(dead_code)]
    ops_library: Library,
    #[allow(dead_code)]
    qwen_library: Library,
}

impl QwenRuntime {
    /// `qwen_library` is `libventuri_qwen.so`; `operators` is the
    /// `libventuri_ops_*.so` it was linked against.
    pub fn load(qwen_library: impl AsRef<Path>, operators: impl AsRef<Path>) -> Result<QwenRuntime> {
        let resolve = |path: &Path, what: &str| -> Result<PathBuf> {
            std::fs::canonicalize(crate::expand_user(path))
                .map_err(|error| Error::abi(format!("{what} is unavailable: {error}")))
        };
        let qwen_path = resolve(qwen_library.as_ref(), "Qwen runtime library")?;
        let ops_path = resolve(operators.as_ref(), "Operator library")?;
        unsafe {
            // Open the operator library first, so the runtime's SONAME
            // dependency resolves to this exact instance.
            let ops = Library::new(&ops_path)
                .map_err(|error| Error::abi(format!("Operator library cannot be loaded: {error}")))?;
            let blocks_abi = symbol!(ops, "venturi_blocks_abi", FnBlocksAbi);
            if blocks_abi() != VENTURI_OPS_ABI {
                return Err(Error::abi("Venturi blocks ABI mismatch; rebuild explicitly"));
            }
            let architecture = symbol!(ops, "venturi_blocks_arch", FnBlocksArch)();
            if !matches!(architecture, 70 | 89) {
                return Err(Error::abi("Unsupported Venturi blocks architecture tag"));
            }
            let qwen = Library::new(&qwen_path).map_err(|error| {
                Error::abi(format!("Qwen runtime library cannot be loaded: {error}"))
            })?;
            if symbol!(qwen, "venturi_qwen_abi", FnQwenAbi)() != VENTURI_QWEN_ABI {
                return Err(Error::abi("Qwen runtime ABI mismatch; rebuild explicitly"));
            }
            if symbol!(qwen, "venturi_qwen_arch", FnQwenArch)() != architecture {
                return Err(Error::abi("Qwen and operator architectures differ"));
            }
            if symbol!(qwen, "venturi_qwen_required_ops_abi", FnQwenRequiredOpsAbi)()
                != blocks_abi()
            {
                return Err(Error::abi("Qwen requires a different operator ABI"));
            }
            if symbol!(qwen, "venturi_qwen_ops_identity", FnQwenOpsIdentity)()
                != blocks_abi as usize as *const c_void
            {
                return Err(Error::abi(
                    "Qwen is linked to a different operator library instance",
                ));
            }
            let sizes: [u64; 4] = {
                let mut out = [0u64; 4];
                if symbol!(qwen, "venturi_qwen_sizes", FnQwenSizes)(out.as_mut_ptr()) < 0 {
                    return Err(Error::abi(
                        "Native Qwen descriptor ABI mismatch; rebuild explicitly",
                    ));
                }
                out
            };
            if sizes
                != [
                    std::mem::size_of::<VRConfig>() as u64,
                    std::mem::size_of::<VRSpan>() as u64,
                    std::mem::size_of::<VRMatrix>() as u64,
                    std::mem::size_of::<VRLayer>() as u64,
                ]
            {
                return Err(Error::abi(
                    "Native Qwen descriptor ABI mismatch; rebuild explicitly",
                ));
            }
            Ok(QwenRuntime {
                ops_path,
                qwen_path,
                architecture,
                blocks_abi,
                create: symbol!(qwen, "venturi_qwen_create", FnQwenCreate),
                destroy: symbol!(qwen, "venturi_qwen_destroy", FnQwenDestroy),
                session: symbol!(qwen, "venturi_qwen_session", FnQwenSession),
                session_destroy: symbol!(qwen, "venturi_qwen_session_destroy", FnQwenSessionDestroy),
                generate: symbol!(qwen, "venturi_qwen_generate", FnQwenGenerate),
                forward: symbol!(qwen, "venturi_qwen_forward", FnQwenForward),
                info: symbol!(qwen, "venturi_qwen_info", FnQwenInfo),
                linear_plan_info: symbol!(
                    qwen,
                    "venturi_qwen_linear_plan_info",
                    FnQwenLinearPlanInfo
                ),
                parallel_info: symbol!(qwen, "venturi_qwen_parallel_info", FnQwenParallelInfo),
                timings: symbol!(qwen, "venturi_qwen_timings", FnQwenTimings),
                reset: symbol!(qwen, "venturi_qwen_reset", FnQwenReset),
                error: symbol!(qwen, "venturi_qwen_error", FnQwenError),
                ops_library: ops,
                qwen_library: qwen,
            })
        }
    }

    pub fn failure(&self) -> Error {
        let text = unsafe { CStr::from_ptr((self.error)()) }.to_string_lossy();
        Error::native(text.into_owned())
    }

    /// The native linear plan actually prepared for a weight bit width:
    /// bits, group, activation passes, family, min HMMA tokens, shadow flag.
    pub fn linear_plan_info(&self, handle: *mut c_void, bits: i32) -> Result<[u64; 6]> {
        let mut out = [0u64; 6];
        self.check(unsafe { (self.linear_plan_info)(handle, bits, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Native entry points report failure as a negative result.
    pub fn check(&self, result: i32) -> Result<()> {
        if result < 0 {
            Err(self.failure())
        } else {
            Ok(())
        }
    }
}

/// Host-constant kernel library: device-libm preparation the host must not
/// reimplement. A CPU `exp` differs from the reference device `exp` by one ULP
/// for about 30% of a real checkpoint's gate constants.
pub struct HostConstants {
    pub path: PathBuf,
    pub architecture: i32,
    exp_f32: FnHostExpF32,
    error: FnHostError,
    _library: Library,
}

impl HostConstants {
    pub fn load(library: impl AsRef<Path>) -> Result<HostConstants> {
        let path = std::fs::canonicalize(crate::expand_user(library.as_ref()))
            .map_err(|error| Error::abi(format!("Host constants library is unavailable: {error}")))?;
        unsafe {
            let loaded = Library::new(&path).map_err(|error| {
                Error::abi(format!("Host constants library cannot be loaded: {error}"))
            })?;
            if symbol!(loaded, "venturi_host_abi", FnHostAbi)() != VENTURI_HOST_ABI {
                return Err(Error::abi("Host constants ABI mismatch; rebuild explicitly"));
            }
            let architecture = symbol!(loaded, "venturi_host_arch", FnHostArch)();
            if !matches!(architecture, 70 | 89) {
                return Err(Error::abi("Unsupported host constants architecture tag"));
            }
            Ok(HostConstants {
                path,
                architecture,
                exp_f32: symbol!(loaded, "venturi_host_exp_f32", FnHostExpF32),
                error: symbol!(loaded, "venturi_host_error", FnHostError),
                _library: loaded,
            })
        }
    }

    fn failure(&self) -> Error {
        let text = unsafe { CStr::from_ptr((self.error)()) }.to_string_lossy();
        Error::native(text.into_owned())
    }

    /// out[i] = exp(a[i]) in FP32, evaluated on the device and read back.
    pub fn exp_f32(&self, cuda: &Cuda, device: i32, values: &[f32]) -> Result<Vec<f32>> {
        let input = cuda.upload(&f32_bytes(values))?;
        let output = cuda.allocate(values.len() * 4)?;
        let result = unsafe {
            (self.exp_f32)(
                device,
                input.as_ptr().cast::<f32>(),
                output.as_mut_ptr().cast::<f32>(),
                values.len() as c_int,
            )
        };
        if result < 0 {
            return Err(self.failure());
        }
        cuda.synchronize()?;
        let bytes = cuda.download(&output, values.len() * 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect())
    }
}

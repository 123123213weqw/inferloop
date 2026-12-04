//! CUDA driver access for the host's small constant uploads.
//!
//! The native libraries statically link the CUDA runtime and run on a device's
//! primary context. This module retains that same context, so device pointers
//! allocated here are valid for the native descriptors. A context is
//! thread-bound: `Cuda` and its buffers are neither `Send` nor `Sync`.

use std::ffi::{c_int, CStr};
use std::os::raw::c_void;

use libloading::Library;
use venturi_sys::{
    CuCtxSetCurrent, CuCtxSynchronize, CuDeviceGet, CuDeviceGetAttribute, CuDeviceGetCount,
    CuDevicePrimaryCtxRelease_v2, CuDevicePrimaryCtxRetain, CuDriverGetVersion, CuGetErrorString,
    CuInit, CuMemAlloc, CuMemFree, CuMemGetInfo, CuMemcpyDtoH, CuMemcpyHtoD,
    CUDA_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CUDA_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CUcontext,
    CUdevice, CUdeviceptr, CUresult,
};

use crate::{Error, Result};

macro_rules! symbol {
    ($library:expr, $name:literal, $ty:ty) => {
        *$library
            .get::<$ty>(concat!($name, "\0").as_bytes())
            .map_err(|error| {
                Error::cuda(format!(
                    "CUDA driver export {} is absent: {error}",
                    stringify!($name)
                ))
            })?
    };
}

struct Driver {
    init: CuInit,
    driver_get_version: CuDriverGetVersion,
    device_get_count: CuDeviceGetCount,
    device_get: CuDeviceGet,
    device_get_attribute: CuDeviceGetAttribute,
    primary_ctx_retain: CuDevicePrimaryCtxRetain,
    primary_ctx_release: CuDevicePrimaryCtxRelease_v2,
    ctx_set_current: CuCtxSetCurrent,
    ctx_synchronize: CuCtxSynchronize,
    mem_get_info: CuMemGetInfo,
    mem_alloc: CuMemAlloc,
    mem_free: CuMemFree,
    memcpy_htod: CuMemcpyHtoD,
    memcpy_dtoh: CuMemcpyDtoH,
    get_error_string: CuGetErrorString,
    // Declared last so it is dropped after every field that points into it.
    _library: Library,
}

impl Driver {
    /// Name the failing entry point: "cuMemAlloc: out of memory".
    fn check(&self, call: &str, result: CUresult) -> Result<()> {
        if result == 0 {
            return Ok(());
        }
        unsafe {
            let mut text = std::ptr::null();
            (self.get_error_string)(result, &mut text);
            let message = if text.is_null() {
                format!("driver error {result}")
            } else {
                CStr::from_ptr(text).to_string_lossy().into_owned()
            };
            Err(Error::cuda(format!("{call}: {message}")))
        }
    }
}

pub struct Cuda {
    driver: Driver,
    device: CUdevice,
    context: CUcontext,
    pub ordinal: i32,
    pub capability: (i32, i32),
    pub driver_version: i32,
}

impl Cuda {
    /// Initialize the driver and retain device `ordinal`'s primary context.
    pub fn open(ordinal: i32) -> Result<Cuda> {
        unsafe {
            let library = Library::new("libcuda.so.1")
                .map_err(|error| Error::cuda(format!("cuInit: driver library cannot be loaded: {error}")))?;
            let release = library
                .get::<CuDevicePrimaryCtxRelease_v2>(b"cuDevicePrimaryCtxRelease_v2\0")
                .or_else(|_| {
                    library.get::<CuDevicePrimaryCtxRelease_v2>(
                        b"cuDevicePrimaryCtxRelease\0",
                    )
                })
                .map_err(|error| {
                    Error::cuda(format!(
                        "CUDA driver export cuDevicePrimaryCtxRelease is absent: {error}"
                    ))
                })?;
            let driver = Driver {
                init: symbol!(library, "cuInit", CuInit),
                driver_get_version: symbol!(library, "cuDriverGetVersion", CuDriverGetVersion),
                device_get_count: symbol!(library, "cuDeviceGetCount", CuDeviceGetCount),
                device_get: symbol!(library, "cuDeviceGet", CuDeviceGet),
                device_get_attribute: symbol!(
                    library,
                    "cuDeviceGetAttribute",
                    CuDeviceGetAttribute
                ),
                primary_ctx_retain: symbol!(
                    library,
                    "cuDevicePrimaryCtxRetain",
                    CuDevicePrimaryCtxRetain
                ),
                primary_ctx_release: *release,
                ctx_set_current: symbol!(library, "cuCtxSetCurrent", CuCtxSetCurrent),
                ctx_synchronize: symbol!(library, "cuCtxSynchronize", CuCtxSynchronize),
                // cuda.h maps these to their _v2 entry points; the unversioned
                // exports are CUDA 3.x stubs that reject a 4.0+ context.
                mem_get_info: symbol!(library, "cuMemGetInfo_v2", CuMemGetInfo),
                mem_alloc: symbol!(library, "cuMemAlloc_v2", CuMemAlloc),
                mem_free: symbol!(library, "cuMemFree_v2", CuMemFree),
                memcpy_htod: symbol!(library, "cuMemcpyHtoD_v2", CuMemcpyHtoD),
                memcpy_dtoh: symbol!(library, "cuMemcpyDtoH_v2", CuMemcpyDtoH),
                get_error_string: symbol!(library, "cuGetErrorString", CuGetErrorString),
                _library: library,
            };
            driver.check("cuInit", (driver.init)(0))?;
            let mut count: c_int = 0;
            driver.check("cuDeviceGetCount", (driver.device_get_count)(&mut count))?;
            if !(0..count).contains(&ordinal) {
                return Err(Error::cuda(format!(
                    "CUDA device {ordinal} is out of range; {count} device(s) are present"
                )));
            }
            let mut device: CUdevice = 0;
            driver.check("cuDeviceGet", (driver.device_get)(&mut device, ordinal))?;
            let (mut major, mut minor) = (0, 0);
            let attribute = driver.device_get_attribute;
            driver.check(
                "cuDeviceGetAttribute(compute capability major)",
                attribute(&mut major, CUDA_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
            )?;
            driver.check(
                "cuDeviceGetAttribute(compute capability minor)",
                attribute(&mut minor, CUDA_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
            )?;
            let mut version = 0;
            driver.check("cuDriverGetVersion", (driver.driver_get_version)(&mut version))?;
            let mut context: CUcontext = std::ptr::null_mut();
            let retained = driver
                .check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut context, device),
                )
                .and_then(|()| driver.check("cuCtxSetCurrent", (driver.ctx_set_current)(context)));
            if let Err(error) = retained {
                if !context.is_null() {
                    (driver.primary_ctx_release)(device);
                }
                return Err(error);
            }
            Ok(Cuda {
                driver,
                device,
                context,
                ordinal,
                capability: (major, minor),
                driver_version: version,
            })
        }
    }

    pub fn free_and_total_bytes(&self) -> Result<(u64, u64)> {
        let (mut free, mut total) = (0usize, 0usize);
        self.driver.check(
            "cuMemGetInfo",
            unsafe { (self.driver.mem_get_info)(&mut free, &mut total) },
        )?;
        Ok((free as u64, total as u64))
    }

    pub fn synchronize(&self) -> Result<()> {
        self.driver
            .check("cuCtxSynchronize", unsafe { (self.driver.ctx_synchronize)() })
    }

    /// Uninitialized device memory.
    pub fn allocate<'a>(&'a self, bytes: usize) -> Result<DeviceBuffer<'a>> {
        let mut pointer: CUdeviceptr = 0;
        self.driver.check(
            "cuMemAlloc",
            unsafe { (self.driver.mem_alloc)(&mut pointer, bytes) },
        )?;
        Ok(DeviceBuffer {
            driver: &self.driver,
            pointer,
            bytes,
        })
    }

    /// Synchronous host-to-device copy of one owned constant.
    pub fn upload<'a>(&'a self, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
        let buffer = self.allocate(bytes.len())?;
        buffer.driver.check(
            "cuMemcpyHtoD",
            unsafe {
                (buffer.driver.memcpy_htod)(buffer.pointer, bytes.as_ptr().cast(), bytes.len())
            },
        )?;
        Ok(buffer)
    }

    /// Synchronous device-to-host copy of a whole buffer.
    pub fn download(&self, source: &DeviceBuffer<'_>, bytes: usize) -> Result<Vec<u8>> {
        if bytes > source.bytes {
            return Err(Error::cuda("cuMemcpyDtoH: device read exceeds the buffer"));
        }
        let mut data = vec![0u8; bytes];
        self.driver.check(
            "cuMemcpyDtoH",
            unsafe { (self.driver.memcpy_dtoh)(data.as_mut_ptr().cast(), source.pointer, bytes) },
        )?;
        Ok(data)
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        unsafe {
            (self.driver.ctx_set_current)(self.context);
            (self.driver.primary_ctx_release)(self.device);
        }
    }
}

/// Device memory owned by the host until the native constructor copies it.
pub struct DeviceBuffer<'a> {
    driver: &'a Driver,
    pointer: CUdeviceptr,
    bytes: usize,
}

impl DeviceBuffer<'_> {
    pub fn as_ptr(&self) -> *const c_void {
        self.pointer as *const c_void
    }

    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.pointer as *mut c_void
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        unsafe { (self.driver.mem_free)(self.pointer) };
    }
}

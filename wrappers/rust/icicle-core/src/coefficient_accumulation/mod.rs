use icicle_core::errors::eIcicleError;
use icicle_runtime::{
    memory::{DeviceSlice, DeviceVec, HostOrDeviceSlice},
    stream::IcicleStream,
};

/// Configuration for coefficient accumulation operations
#[repr(C)]
#[derive(Debug, Clone, Default)]
pub struct CoefficientAccumulationConfig {
    pub stream_handle: *const std::ffi::c_void,
    pub is_async: bool,
}

impl CoefficientAccumulationConfig {
    pub fn default() -> Self {
        Self {
            stream_handle: std::ptr::null(),
            is_async: false,
        }
    }
}

/// GPU-accelerated coefficient accumulation
/// Processes millions of field operations in parallel on GPU
pub fn coefficient_accumulation<F>(
    c_values: &(impl HostOrDeviceSlice<F> + ?Sized),
    m_values: &(impl HostOrDeviceSlice<F> + ?Sized),
    res: &(impl HostOrDeviceSlice<F> + ?Sized),
    out_buff: &mut (impl HostOrDeviceSlice<F> + ?Sized),
    nof_coef: u32,
    n_coef: u32,
    config: &CoefficientAccumulationConfig,
) -> Result<(), eIcicleError>
where
    F: icicle_core::traits::FieldImpl,
{
    // Call the C++ implementation through FFI
    let result = unsafe {
        coefficient_accumulation_raw(
            c_values.as_ptr(),
            m_values.as_ptr(),
            res.as_ptr(),
            out_buff.as_mut_ptr(),
            nof_coef,
            n_coef,
            config,
        )
    };

    if result == eIcicleError::eIcicleSuccess {
        Ok(())
    } else {
        Err(result)
    }
}

/// Raw FFI function for coefficient accumulation
#[link_name = "bn254_coefficient_accumulation"]
extern "C" {
    fn coefficient_accumulation_raw<F>(
        c_values: *const F,
        m_values: *const F,
        res: *const F,
        out_buff: *mut F,
        nof_coef: u32,
        n_coef: u32,
        config: *const CoefficientAccumulationConfig,
    ) -> eIcicleError;
}

/// Convenience function for GPU-accelerated coefficient accumulation
pub fn accumulate_coefficients_gpu<F>(
    c_values: &DeviceVec<F>,
    m_values: &DeviceVec<F>,
    res: &DeviceVec<F>,
    out_buff: &mut DeviceVec<F>,
    nof_coef: usize,
    n_coef: usize,
    stream: &IcicleStream,
) -> Result<(), eIcicleError>
where
    F: icicle_core::traits::FieldImpl,
{
    let mut config = CoefficientAccumulationConfig::default();
    config.stream_handle = stream.into();
    config.is_async = true;

    coefficient_accumulation(
        &c_values[..],
        &m_values[..],
        &res[..],
        &mut out_buff[..],
        nof_coef as u32,
        n_coef as u32,
        &config,
    )
}

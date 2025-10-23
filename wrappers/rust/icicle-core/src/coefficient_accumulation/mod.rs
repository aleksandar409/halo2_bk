use crate::traits::FieldImpl;
use icicle_runtime::{
    errors::eIcicleError, memory::HostOrDeviceSlice, stream::IcicleStreamHandle,
};

#[repr(C)]
#[derive(Debug, Clone)]
pub struct CoefficientAccumulationConfig {
    pub stream_handle: IcicleStreamHandle,
    pub is_data_on_device: bool,
    pub is_async: bool,
}

impl CoefficientAccumulationConfig {
    pub fn default() -> Self {
        Self {
            stream_handle: std::ptr::null_mut(),
            is_data_on_device: false,
            is_async: false,
        }
    }
}

impl Default for CoefficientAccumulationConfig {
    fn default() -> Self {
        Self::default()
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct CoefficientAccumulationData<F> {
    pub c_values: *const F,
    pub m_values: *const F,
    pub res: *const F,
    pub out_buff: *mut F,
    pub nof_coef: u32,
    pub n_coef: u32,
}

impl<F> CoefficientAccumulationData<F> {
    pub fn new(
        c_values: *const F,
        m_values: *const F,
        res: *const F,
        out_buff: *mut F,
        nof_coef: u32,
        n_coef: u32,
    ) -> Self {
        Self {
            c_values,
            m_values,
            res,
            out_buff,
            nof_coef,
            n_coef,
        }
    }
}

/// GPU-accelerated coefficient accumulation
/// Processes millions of field operations in parallel on GPU
pub fn coefficient_accumulation<F>(
    data: &CoefficientAccumulationData<F>,
    config: &CoefficientAccumulationConfig,
) -> Result<(), eIcicleError>
where
    F: FieldImpl,
{
    let result = unsafe {
        coefficient_accumulation_raw(
            data as *const CoefficientAccumulationData<F> as *const std::ffi::c_void,
            config as *const CoefficientAccumulationConfig as *const std::ffi::c_void,
        )
    };

    if result == eIcicleError::Success {
        Ok(())
    } else {
        Err(result)
    }
}

/// Raw FFI function for coefficient accumulation
#[link_name = "bn254_coefficient_accumulation"]
extern "C" {
    fn coefficient_accumulation_raw(
        data: *const std::ffi::c_void,
        config: *const std::ffi::c_void,
    ) -> eIcicleError;
}

/// Convenience function for GPU-accelerated coefficient accumulation
pub fn accumulate_coefficients_gpu<F>(
    c_values: &[F],
    m_values: &[F],
    res: &[F],
    out_buff: &mut [F],
    nof_coef: u32,
    n_coef: u32,
    stream: &IcicleStreamHandle,
) -> Result<(), eIcicleError>
where
    F: FieldImpl,
{
    let data = CoefficientAccumulationData::new(
        c_values.as_ptr(),
        m_values.as_ptr(),
        res.as_ptr(),
        out_buff.as_mut_ptr(),
        nof_coef,
        n_coef,
    );

    let config = CoefficientAccumulationConfig {
        stream_handle: *stream,
        is_data_on_device: true,
        is_async: true,
    };

    coefficient_accumulation(&data, &config)
}

/// GPU-accelerated coefficient accumulation with mixed types (u32 indices + field values)
/// This function supports the correct types for the CUDA kernel:
/// - c_values, m_values: u32 indices
/// - res, out_buff: field values
pub fn accumulate_coefficients_gpu_mixed<F>(
    c_values: &[u32],
    m_values: &[u32],
    res: &[F],
    out_buff: &mut [F],
    nof_coef: u32,
    n_coef: u32,
    stream: &IcicleStreamHandle,
) -> Result<(), eIcicleError>
where
    F: FieldImpl,
{
    let data = CoefficientAccumulationData::new(
        c_values.as_ptr() as *const F,  // Cast u32* to F* for the data structure
        m_values.as_ptr() as *const F,  // Cast u32* to F* for the data structure
        res.as_ptr(),
        out_buff.as_mut_ptr(),
        nof_coef,
        n_coef,
    );

    let config = CoefficientAccumulationConfig {
        stream_handle: *stream,
        is_data_on_device: true,
        is_async: true,
    };

    coefficient_accumulation(&data, &config)
}

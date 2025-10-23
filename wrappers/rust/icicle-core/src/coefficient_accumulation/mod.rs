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

/// Trait for coefficient accumulation operations
pub trait CoefficientAccumulationOps<F: FieldImpl> {
    fn coefficient_accumulation(
        data: &CoefficientAccumulationData<F>,
        config: &CoefficientAccumulationConfig,
    ) -> Result<(), eIcicleError>;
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

    <F as FieldImpl>::Config::coefficient_accumulation(&data, &config)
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

    <F as FieldImpl>::Config::coefficient_accumulation(&data, &config)
}

/// Macro to implement coefficient accumulation for a specific field
#[macro_export]
macro_rules! impl_coefficient_accumulation {
    (
      $field_prefix:literal,
      $field_prefix_ident:ident,
      $field:ident,
      $field_config:ident
    ) => {
        mod $field_prefix_ident {
            use super::{$field, $field_config};
            use icicle_core::coefficient_accumulation::{CoefficientAccumulationData, CoefficientAccumulationConfig, CoefficientAccumulationOps};
            use icicle_runtime::{errors::eIcicleError, memory::HostOrDeviceSlice};

            extern "C" {
                #[link_name = concat!($field_prefix, "_coefficient_accumulation")]
                pub(crate) fn coefficient_accumulation_ffi(
                    data: *const CoefficientAccumulationData<$field>,
                    config: *const CoefficientAccumulationConfig,
                ) -> eIcicleError;
            }
        }

        impl CoefficientAccumulationOps<$field> for $field_config {
            fn coefficient_accumulation(
                data: &CoefficientAccumulationData<$field>,
                config: &CoefficientAccumulationConfig,
            ) -> Result<(), eIcicleError> {
                unsafe {
                    $field_prefix_ident::coefficient_accumulation_ffi(
                        data as *const CoefficientAccumulationData<$field>,
                        config as *const CoefficientAccumulationConfig,
                    )
                    .wrap()
                }
            }
        }
    };
}
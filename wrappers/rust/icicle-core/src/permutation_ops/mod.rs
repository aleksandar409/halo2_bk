use crate::traits::FieldImpl;
use icicle_runtime::{
    errors::eIcicleError, stream::IcicleStreamHandle,
};

#[repr(C)]
#[derive(Debug, Clone)]
pub struct PermutationConfig {
    pub stream_handle: IcicleStreamHandle,
    pub is_data_on_device: bool,
    pub is_async: bool,
}

impl PermutationConfig {
    pub fn default() -> Self {
        Self {
            stream_handle: std::ptr::null_mut(),
            is_data_on_device: false,
            is_async: false,
        }
    }
}

impl Default for PermutationConfig {
    fn default() -> Self {
        Self::default()
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct PermutationData<T> {
    pub permutation_products: *const *const T,
    pub fixed_cosets: *const T,
    pub advice_cosets: *const T,
    pub instance_cosets: *const T,
    pub perm_cosets: *const *const T,
    pub l0: *const T,
    pub l_last: *const T,
    pub l_active_row: *const T,
    pub column_types: *const i32,
    pub column_indices: *const i32,
    pub beta: *const T,
    pub gamma: *const T,
    pub y: *const T,
    pub delta_start: *const T,
    pub extended_omega: *const T,
    pub extended_len: u32,
    pub num_sets: u32,
    pub chunk_len: u32,
    pub num_fixed: u32,
    pub num_advice: u32,
    pub num_instance: u32,
    pub rot_scale: u32,
    pub isize: i32,
    pub blinding_factors: i32,
}

impl<T> PermutationData<T> {
    pub fn new(
        permutation_products: *const *const T,
        fixed_cosets: *const T,
        advice_cosets: *const T,
        instance_cosets: *const T,
        perm_cosets: *const *const T,
        l0: *const T,
        l_last: *const T,
        l_active_row: *const T,
        column_types: *const i32,
        column_indices: *const i32,
        beta: *const T,
        gamma: *const T,
        y: *const T,
        delta_start: *const T,
        extended_omega: *const T,
        extended_len: u32,
        num_sets: u32,
        chunk_len: u32,
        num_fixed: u32,
        num_advice: u32,
        num_instance: u32,
        rot_scale: u32,
        isize: i32,
        blinding_factors: i32,
    ) -> Self {
        Self {
            permutation_products,
            fixed_cosets,
            advice_cosets,
            instance_cosets,
            perm_cosets,
            l0,
            l_last,
            l_active_row,
            column_types,
            column_indices,
            beta,
            gamma,
            y,
            delta_start,
            extended_omega,
            extended_len,
            num_sets,
            chunk_len,
            num_fixed,
            num_advice,
            num_instance,
            rot_scale,
            isize,
            blinding_factors,
        }
    }
}

use icicle_runtime::memory::HostOrDeviceSlice;

// FFI binding for BN254
mod bn254 {
    use super::*;
    use crate::traits::FieldImpl;

    extern "C" {
        #[link_name = "bn254_permutation_evaluation"]
        pub(crate) fn permutation_evaluation_ffi(
            perm_data: *const PermutationData<std::ffi::c_void>,
            config: *const PermutationConfig,
            results: *mut std::ffi::c_void,
        ) -> eIcicleError;
    }
}

pub fn permutation_evaluation<F: FieldImpl>(
    perm_data: &PermutationData<F>,
    config: &PermutationConfig,
    results: &mut (impl HostOrDeviceSlice<F> + ?Sized),
) -> Result<(), eIcicleError> {
    let results_ptr = results.as_mut_ptr();
    let result = unsafe {
        bn254::permutation_evaluation_ffi(
            perm_data as *const PermutationData<F> as *const PermutationData<std::ffi::c_void>,
            config as *const PermutationConfig,
            results_ptr as *mut std::ffi::c_void,
        )
    };
    
    match result {
        eIcicleError::Success => Ok(()),
        e => Err(e),
    }
}


// gemm_gpu (08/12): helpers comuns em ../../gpu_common/common.rs (fonte única);
// tamanho de workgroup vem do perfil da placa (set-device-profile).
wit_bindgen::generate!({
    world: "gemmworld-gpu",
    path: "wit",
    generate_all,
});

use exports::planner::gemmworld::plan::Guest;
use wasi::webgpu::webgpu;
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::HashMap;

include!("../../gpu_common/common.rs");

const SHADER: &str = include_str!("gemm.wgsl");

struct Component;

struct W { w: webgpu::GpuBuffer, b: webgpu::GpuBuffer }
thread_local! { static WC: RefCell<HashMap<String, W>> = RefCell::new(HashMap::new()); }

impl Guest for Component {
    fn set_device_profile(profile: Vec<u32>) {
        perfil_set(&profile);
    }
    fn gemm_load_weights(dev: &webgpu::GpuDevice, weight_id: String, weights: Vec<f32>, bias: Vec<f32>) {
        let w = W { w: sbuf(dev, &weights), b: sbuf(dev, &bias) };
        WC.with(|c| c.borrow_mut().insert(weight_id, w));
    }
    fn gemm_r(dev: &webgpu::GpuDevice, weight_id: String, in_features: u32, out_features: u32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let out = obuf(dev, out_features as usize);
        WC.with(|c| {
            let c = c.borrow();
            let w = c.get(&weight_id).unwrap_or_else(|| panic!("gemm: {} sem load", weight_id));
            let pr = ubuf(dev, &[in_features, out_features]);
            // um workgroup (WG threads, perfil de redução) por neurônio; grade 2-D acima de 65535
            let gx = out_features.min(65535).max(1);
            run1(dev, "gemm", SHADER, "main", wg_red(), &[&pr, input, &w.w, &w.b, &out], (gx, (out_features + gx - 1) / gx, 1));
        });
        out
    }
}

export!(Component);

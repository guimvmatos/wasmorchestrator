// bn_gpu (08/12): helpers comuns em ../../gpu_common/common.rs (fonte única);
// tamanho de workgroup vem do perfil da placa (set-device-profile).
wit_bindgen::generate!({
    world: "bnworld-gpu",
    path: "wit",
    generate_all,
});

use exports::planner::bnworld::plan::Guest;
use wasi::webgpu::webgpu;
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::HashMap;

include!("../../gpu_common/common.rs");

const SHADER: &str = include_str!("bn.wgsl");

struct Component;

// a/b por canal dependem do epsilon, que só chega na chamada: montados na 1ª vez.
struct Bw { scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>, ab: Option<(f32, webgpu::GpuBuffer, webgpu::GpuBuffer)> }
thread_local! { static WC: RefCell<HashMap<String, Bw>> = RefCell::new(HashMap::new()); }

impl Guest for Component {
    fn set_device_profile(profile: Vec<u32>) {
        perfil_set(&profile);
    }
    fn bn_load_weights(_dev: &webgpu::GpuDevice, weight_id: String, scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>) {
        WC.with(|c| c.borrow_mut().insert(weight_id, Bw { scale, beta, mean, var, ab: None }));
    }
    fn bn_r(dev: &webgpu::GpuDevice, weight_id: String, channels: u32, h_in: u32, w_in: u32, epsilon: f32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let n = (channels * h_in * w_in) as usize;
        let out = obuf(dev, n);
        WC.with(|c| {
            let mut c = c.borrow_mut();
            let w = c.get_mut(&weight_id).unwrap_or_else(|| panic!("bn: {} sem load", weight_id));
            if w.ab.as_ref().map(|(e, _, _)| *e != epsilon).unwrap_or(true) {
                let k = w.scale.len();
                let a: Vec<f32> = (0..k).map(|i| w.scale[i] / (w.var[i] + epsilon).sqrt()).collect();
                let b: Vec<f32> = (0..k).map(|i| w.beta[i] - w.mean[i] * a[i]).collect();
                w.ab = Some((epsilon, sbuf(dev, &a), sbuf(dev, &b)));
            }
            let (_, a, b) = w.ab.as_ref().unwrap();
            let pr = ubuf(dev, &[n as u32, h_in * w_in]);
            let wg = wg_1d();
            run1(dev, "bn", SHADER, "main", wg, &[&pr, input, a, b, &out], grid1(n, wg));
        });
        out
    }
}

export!(Component);

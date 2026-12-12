// convbnsiluadd_gpu (11/12): "casca" do kernel 27. A convolução é a única de
// ../../gpu_common (conv_host.rs + conv.wgsl); aqui o epílogo é act 3:
// out = silu(conv*a + b) + res (resíduo do YOLO, antes um passo de Add à parte).
wit_bindgen::generate!({
    world: "convbnsiluaddworld-gpu",
    path: "wit",
    generate_all,
});

use exports::planner::convbnsiluaddworld::plan::Guest;
use wasi::webgpu::webgpu;
use std::cell::RefCell;
use std::collections::HashMap;

const KNAME: &str = "convbnsiluadd";
/// Ativação do epílogo: 3 = silu + resíduo.
const ACT: u32 = 3;

include!("../../gpu_common/common.rs");
include!("../../gpu_common/conv_host.rs");

struct Component;

impl Guest for Component {
    fn set_device_profile(profile: Vec<u32>) {
        perfil_set(&profile);
    }
    fn convbnsiluadd_load_weights(dev: &webgpu::GpuDevice, weight_id: String, epsilon: f32, weights: Vec<f32>, bias: Vec<f32>, scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>) {
        conv_load_bn(dev, weight_id, epsilon, weights, bias, scale, beta, mean, var);
    }
    fn convbnsiluadd_r(dev: &webgpu::GpuDevice, weight_id: String, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32, input: &webgpu::GpuBuffer, res: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        conv_call_res(dev, &weight_id, ACT, c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups, input, res)
    }
}

export!(Component);

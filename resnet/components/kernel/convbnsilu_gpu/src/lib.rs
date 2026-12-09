// convbnsilu_gpu (08/12): só a "casca" do kernel; o código da convolução é único e
// fica em ../../gpu_common (conv_host.rs + conv.wgsl), igual para conv, convbn,
// convbnrelu e convbnsilu. Aqui muda só a ativação do epílogo (ACT) e como
// os pesos chegam.
wit_bindgen::generate!({
    world: "convbnsiluworld-gpu",
    path: "wit",
    generate_all,
});

use exports::planner::convbnsiluworld::plan::Guest;
use wasi::webgpu::webgpu;
use std::cell::RefCell;
use std::collections::HashMap;

const KNAME: &str = "convbnsilu";
/// Ativação do epílogo: 0 nenhuma, 1 relu, 2 silu.
const ACT: u32 = 2;

include!("../../gpu_common/common.rs");
include!("../../gpu_common/conv_host.rs");

struct Component;

impl Guest for Component {
    fn set_device_profile(profile: Vec<u32>) {
        perfil_set(&profile);
    }
    fn convbnsilu_load_weights(dev: &webgpu::GpuDevice, weight_id: String, epsilon: f32, weights: Vec<f32>, bias: Vec<f32>, scale: Vec<f32>, beta: Vec<f32>, mean: Vec<f32>, var: Vec<f32>) {
        conv_load_bn(dev, weight_id, epsilon, weights, bias, scale, beta, mean, var);
    }
    fn convbnsilu_r(dev: &webgpu::GpuDevice, weight_id: String, c_out: u32, c_in: u32, h_in: u32, w_in: u32, kh: u32, kw: u32, stride: u32, padding: u32, groups: u32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        conv_call(dev, &weight_id, ACT, c_out, c_in, h_in, w_in, kh, kw, stride, padding, groups, input)
    }
}

export!(Component);

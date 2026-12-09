// gap_gpu (08/12): helpers comuns em ../../gpu_common/common.rs (fonte única);
// tamanho de workgroup vem do perfil da placa (set-device-profile).
wit_bindgen::generate!({
    world: "gapworld-gpu",
    path: "wit",
    generate_all,
});

use exports::planner::gapworld::plan::Guest;
use wasi::webgpu::webgpu;
#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::HashMap;

include!("../../gpu_common/common.rs");

const SHADER: &str = include_str!("gap.wgsl");

struct Component;

impl Guest for Component {
    fn set_device_profile(profile: Vec<u32>) {
        perfil_set(&profile);
    }
    fn gap_r(dev: &webgpu::GpuDevice, channels: u32, spatial: u32, input: &webgpu::GpuBuffer) -> webgpu::GpuBuffer {
        let out = obuf(dev, channels as usize);
        let pr = ubuf(dev, &[channels, spatial]);
        // um workgroup por canal (grade 2-D acima de 65535)
        let gx = channels.min(65535).max(1);
        run1(dev, "gap", SHADER, "main", wg_red(), &[&pr, input, &out], (gx, (channels + gx - 1) / gx, 1));
        out
    }
}

export!(Component);

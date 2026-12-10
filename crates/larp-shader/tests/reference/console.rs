//! A console compute program around code under test.

use larp_shader::dxbc::Container;
use larp_shader::emit::{self, HostShader};
use larp_shader::native::{ComputeIo, StageIo};
use larp_shader::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, ShaderError, UsedResource, io, ir,
    resource, structure,
};

/// Lanes of the programs: one wave of 32, the thread group's.
pub const LANES: usize = 32;

/// Translates `code` as a wave32 compute program of one wave. On entry, `s0`
/// to `s3` hold root constants, `s4` the offset of a view table whose first
/// entry is the buffer, `v0` the lane's number.
pub fn translate(code: &[u32]) -> Result<HostShader, ShaderError> {
    let table = |dwords| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: dwords,
        base_register: 0,
        user_data: 4,
        slot: 1,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 64,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                sgprs: 4,
                user_data: 0,
                slot: 0,
                ..table(4)
            },
            table(1),
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        // Five user registers.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [LANES as u32, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        size: 0,
        parts: Vec::new(),
        raw: &[],
    };
    emit::emit(&c, &native, &p, &st?, &io, &res)
}

//! TGSI's vocabulary as its text form spells it: register files, semantics, texture targets,
//! properties and opcodes. The names and their order are Mesa's
//! (`src/gallium/auxiliary/tgsi/tgsi_strings.c`, `tgsi_info_opcodes.h`); the opcode table keeps
//! every opcode Mesa still parses, even the ones the translator refuses, so an unsupported
//! shader is told apart from a malformed one.

/// Looks `word` up in a name table, the way `tgsi_text.c` matches names: case-insensitively and
/// only as a whole word (the caller hands over the whole word).
fn find<T: Copy>(table: &[(T, &str)], word: &str) -> Option<T> {
    table
        .iter()
        .find(|(_, name)| name.eq_ignore_ascii_case(word))
        .map(|&(value, _)| value)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum File {
    Null,
    Constant,
    Input,
    Output,
    Temporary,
    Sampler,
    Address,
    Immediate,
    SystemValue,
    Image,
    SamplerView,
    Buffer,
    Memory,
    ConstantBuffer,
    HardwareAtomic,
}

const FILES: &[(File, &str)] = &[
    (File::Null, "NULL"),
    (File::Constant, "CONST"),
    (File::Input, "IN"),
    (File::Output, "OUT"),
    (File::Temporary, "TEMP"),
    (File::Sampler, "SAMP"),
    (File::Address, "ADDR"),
    (File::Immediate, "IMM"),
    (File::SystemValue, "SV"),
    (File::Image, "IMAGE"),
    (File::SamplerView, "SVIEW"),
    (File::Buffer, "BUFFER"),
    (File::Memory, "MEMORY"),
    (File::ConstantBuffer, "CONSTBUF"),
    (File::HardwareAtomic, "HWATOMIC"),
];

impl File {
    pub fn from_name(word: &str) -> Option<Self> {
        find(FILES, word)
    }
}

/// What an input, output or system value means (`TGSI_SEMANTIC_*`). Varyings are linked between
/// the stages by semantic and index, never by register number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Semantic {
    Position,
    Color,
    BackColor,
    Fog,
    PointSize,
    Generic,
    Normal,
    Face,
    EdgeFlag,
    PrimitiveId,
    InstanceId,
    VertexId,
    Stencil,
    ClipDistance,
    ClipVertex,
    GridSize,
    BlockId,
    BlockSize,
    ThreadId,
    TexCoord,
    PointCoord,
    ViewportIndex,
    Layer,
    SampleId,
    SamplePosition,
    SampleMask,
    InvocationId,
    VertexIdNoBase,
    BaseVertex,
    Patch,
    TessCoord,
    TessOuter,
    TessInner,
    VerticesIn,
    HelperInvocation,
    BaseInstance,
    DrawId,
    WorkDimension,
    SubgroupSize,
    SubgroupInvocation,
    SubgroupEqMask,
    SubgroupGeMask,
    SubgroupGtMask,
    SubgroupLeMask,
    SubgroupLtMask,
    CsUserDataAmd,
    ViewportMask,
}

const SEMANTICS: &[(Semantic, &str)] = &[
    (Semantic::Position, "POSITION"),
    (Semantic::Color, "COLOR"),
    (Semantic::BackColor, "BCOLOR"),
    (Semantic::Fog, "FOG"),
    (Semantic::PointSize, "PSIZE"),
    (Semantic::Generic, "GENERIC"),
    (Semantic::Normal, "NORMAL"),
    (Semantic::Face, "FACE"),
    (Semantic::EdgeFlag, "EDGEFLAG"),
    (Semantic::PrimitiveId, "PRIM_ID"),
    (Semantic::InstanceId, "INSTANCEID"),
    (Semantic::VertexId, "VERTEXID"),
    (Semantic::Stencil, "STENCIL"),
    (Semantic::ClipDistance, "CLIPDIST"),
    (Semantic::ClipVertex, "CLIPVERTEX"),
    (Semantic::GridSize, "GRID_SIZE"),
    (Semantic::BlockId, "BLOCK_ID"),
    (Semantic::BlockSize, "BLOCK_SIZE"),
    (Semantic::ThreadId, "THREAD_ID"),
    (Semantic::TexCoord, "TEXCOORD"),
    (Semantic::PointCoord, "PCOORD"),
    (Semantic::ViewportIndex, "VIEWPORT_INDEX"),
    (Semantic::Layer, "LAYER"),
    (Semantic::SampleId, "SAMPLEID"),
    (Semantic::SamplePosition, "SAMPLEPOS"),
    (Semantic::SampleMask, "SAMPLEMASK"),
    (Semantic::InvocationId, "INVOCATIONID"),
    (Semantic::VertexIdNoBase, "VERTEXID_NOBASE"),
    (Semantic::BaseVertex, "BASEVERTEX"),
    (Semantic::Patch, "PATCH"),
    (Semantic::TessCoord, "TESSCOORD"),
    (Semantic::TessOuter, "TESSOUTER"),
    (Semantic::TessInner, "TESSINNER"),
    (Semantic::VerticesIn, "VERTICESIN"),
    (Semantic::HelperInvocation, "HELPER_INVOCATION"),
    (Semantic::BaseInstance, "BASEINSTANCE"),
    (Semantic::DrawId, "DRAWID"),
    (Semantic::WorkDimension, "WORK_DIM"),
    (Semantic::SubgroupSize, "SUBGROUP_SIZE"),
    (Semantic::SubgroupInvocation, "SUBGROUP_INVOCATION"),
    (Semantic::SubgroupEqMask, "SUBGROUP_EQ_MASK"),
    (Semantic::SubgroupGeMask, "SUBGROUP_GE_MASK"),
    (Semantic::SubgroupGtMask, "SUBGROUP_GT_MASK"),
    (Semantic::SubgroupLeMask, "SUBGROUP_LE_MASK"),
    (Semantic::SubgroupLtMask, "SUBGROUP_LT_MASK"),
    (Semantic::CsUserDataAmd, "CS_USER_DATA_AMD"),
    (Semantic::ViewportMask, "VIEWPORT_MASK"),
];

impl Semantic {
    pub fn from_name(word: &str) -> Option<Self> {
        find(SEMANTICS, word)
    }

    pub fn name(self) -> &'static str {
        SEMANTICS
            .iter()
            .find(|(semantic, _)| *semantic == self)
            .map_or("?", |(_, name)| name)
    }
}

/// A sampler view's or a texture instruction's target (`TGSI_TEXTURE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TextureTarget {
    Buffer,
    OneD,
    TwoD,
    ThreeD,
    Cube,
    Rect,
    Shadow1D,
    Shadow2D,
    ShadowRect,
    OneDArray,
    TwoDArray,
    Shadow1DArray,
    Shadow2DArray,
    ShadowCube,
    TwoDMultisample,
    TwoDArrayMultisample,
    CubeArray,
    ShadowCubeArray,
    Unknown,
}

const TEXTURE_TARGETS: &[(TextureTarget, &str)] = &[
    (TextureTarget::Buffer, "BUFFER"),
    (TextureTarget::OneD, "1D"),
    (TextureTarget::TwoD, "2D"),
    (TextureTarget::ThreeD, "3D"),
    (TextureTarget::Cube, "CUBE"),
    (TextureTarget::Rect, "RECT"),
    (TextureTarget::Shadow1D, "SHADOW1D"),
    (TextureTarget::Shadow2D, "SHADOW2D"),
    (TextureTarget::ShadowRect, "SHADOWRECT"),
    (TextureTarget::OneDArray, "1D_ARRAY"),
    (TextureTarget::TwoDArray, "2D_ARRAY"),
    (TextureTarget::Shadow1DArray, "SHADOW1D_ARRAY"),
    (TextureTarget::Shadow2DArray, "SHADOW2D_ARRAY"),
    (TextureTarget::ShadowCube, "SHADOWCUBE"),
    (TextureTarget::TwoDMultisample, "2D_MSAA"),
    (TextureTarget::TwoDArrayMultisample, "2D_ARRAY_MSAA"),
    (TextureTarget::CubeArray, "CUBEARRAY"),
    (TextureTarget::ShadowCubeArray, "SHADOWCUBEARRAY"),
    (TextureTarget::Unknown, "UNKNOWN"),
];

impl TextureTarget {
    pub fn from_name(word: &str) -> Option<Self> {
        find(TEXTURE_TARGETS, word)
    }

    pub fn name(self) -> &'static str {
        TEXTURE_TARGETS
            .iter()
            .find(|(target, _)| *target == self)
            .map_or("?", |(_, name)| name)
    }

    pub fn is_shadow(self) -> bool {
        matches!(
            self,
            Self::Shadow1D
                | Self::Shadow2D
                | Self::ShadowRect
                | Self::Shadow1DArray
                | Self::Shadow2DArray
                | Self::ShadowCube
                | Self::ShadowCubeArray
        )
    }

    /// The target with the depth comparison taken away: what a sampler view of it holds.
    pub fn without_shadow(self) -> Self {
        match self {
            Self::Shadow1D => Self::OneD,
            Self::Shadow2D => Self::TwoD,
            Self::ShadowRect => Self::Rect,
            Self::Shadow1DArray => Self::OneDArray,
            Self::Shadow2DArray => Self::TwoDArray,
            Self::ShadowCube => Self::Cube,
            Self::ShadowCubeArray => Self::CubeArray,
            other => other,
        }
    }
}

/// What a sampler view's channels hold (`TGSI_RETURN_TYPE_*`); decides `sampler`, `isampler` or
/// `usampler`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ReturnType {
    Unorm,
    Snorm,
    SignedInt,
    UnsignedInt,
    #[default]
    Float,
}

const RETURN_TYPES: &[(ReturnType, &str)] = &[
    (ReturnType::Unorm, "UNORM"),
    (ReturnType::Snorm, "SNORM"),
    (ReturnType::SignedInt, "SINT"),
    (ReturnType::UnsignedInt, "UINT"),
    (ReturnType::Float, "FLOAT"),
];

impl ReturnType {
    pub fn from_name(word: &str) -> Option<Self> {
        find(RETURN_TYPES, word)
    }
}

/// How a fragment shader input is interpolated (`TGSI_INTERPOLATE_*`). `Color` is perspective
/// unless the rasterizer asks for flat shading, which is why it is in the shader key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Interpolation {
    Constant,
    Linear,
    #[default]
    Perspective,
    Color,
}

const INTERPOLATIONS: &[(Interpolation, &str)] = &[
    (Interpolation::Constant, "CONSTANT"),
    (Interpolation::Linear, "LINEAR"),
    (Interpolation::Perspective, "PERSPECTIVE"),
    (Interpolation::Color, "COLOR"),
];

impl Interpolation {
    pub fn from_name(word: &str) -> Option<Self> {
        find(INTERPOLATIONS, word)
    }
}

/// Where in the pixel an input is sampled (`TGSI_INTERPOLATE_LOC_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum InterpolationLocation {
    #[default]
    Center,
    Centroid,
    Sample,
}

const INTERPOLATION_LOCATIONS: &[(InterpolationLocation, &str)] = &[
    (InterpolationLocation::Center, "CENTER"),
    (InterpolationLocation::Centroid, "CENTROID"),
    (InterpolationLocation::Sample, "SAMPLE"),
];

impl InterpolationLocation {
    pub fn from_name(word: &str) -> Option<Self> {
        find(INTERPOLATION_LOCATIONS, word)
    }
}

/// `IMM[n] <type> {...}`. The 64-bit types are parsed only to be refused: GLSL ES has no
/// doubles or 64-bit integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImmediateType {
    Float32,
    Uint32,
    Int32,
    Float64,
    Uint64,
    Int64,
}

const IMMEDIATE_TYPES: &[(ImmediateType, &str)] = &[
    (ImmediateType::Float32, "FLT32"),
    (ImmediateType::Uint32, "UINT32"),
    (ImmediateType::Int32, "INT32"),
    (ImmediateType::Float64, "FLT64"),
    (ImmediateType::Uint64, "UINT64"),
    (ImmediateType::Int64, "INT64"),
];

impl ImmediateType {
    pub fn from_name(word: &str) -> Option<Self> {
        find(IMMEDIATE_TYPES, word)
    }
}

/// `PROPERTY <name> <value>` (`TGSI_PROPERTY_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Property {
    GsInputPrimitive,
    GsOutputPrimitive,
    GsMaxOutputVertices,
    FsCoordOrigin,
    FsCoordPixelCenter,
    FsColor0WritesAllColorBuffers,
    FsDepthLayout,
    VsProhibitUserClipPlanes,
    GsInvocations,
    VsWindowSpacePosition,
    TcsVerticesOut,
    TesPrimitiveMode,
    TesSpacing,
    TesVertexOrderClockwise,
    TesPointMode,
    NumClipDistancesEnabled,
    NumCullDistancesEnabled,
    FsEarlyDepthStencil,
    FsPostDepthCoverage,
    NextShader,
    CsFixedBlockWidth,
    CsFixedBlockHeight,
    CsFixedBlockDepth,
    LegacyMathRules,
    VsBlitSgprsAmd,
    CsUserDataComponentsAmd,
    LayerViewportRelative,
    FsBlendEquationAdvanced,
    SeparableProgram,
}

const PROPERTIES: &[(Property, &str)] = &[
    (Property::GsInputPrimitive, "GS_INPUT_PRIMITIVE"),
    (Property::GsOutputPrimitive, "GS_OUTPUT_PRIMITIVE"),
    (Property::GsMaxOutputVertices, "GS_MAX_OUTPUT_VERTICES"),
    (Property::FsCoordOrigin, "FS_COORD_ORIGIN"),
    (Property::FsCoordPixelCenter, "FS_COORD_PIXEL_CENTER"),
    (
        Property::FsColor0WritesAllColorBuffers,
        "FS_COLOR0_WRITES_ALL_CBUFS",
    ),
    (Property::FsDepthLayout, "FS_DEPTH_LAYOUT"),
    (Property::VsProhibitUserClipPlanes, "VS_PROHIBIT_UCPS"),
    (Property::GsInvocations, "GS_INVOCATIONS"),
    (Property::VsWindowSpacePosition, "VS_WINDOW_SPACE_POSITION"),
    (Property::TcsVerticesOut, "TCS_VERTICES_OUT"),
    (Property::TesPrimitiveMode, "TES_PRIM_MODE"),
    (Property::TesSpacing, "TES_SPACING"),
    (Property::TesVertexOrderClockwise, "TES_VERTEX_ORDER_CW"),
    (Property::TesPointMode, "TES_POINT_MODE"),
    (Property::NumClipDistancesEnabled, "NUM_CLIPDIST_ENABLED"),
    (Property::NumCullDistancesEnabled, "NUM_CULLDIST_ENABLED"),
    (Property::FsEarlyDepthStencil, "FS_EARLY_DEPTH_STENCIL"),
    (Property::FsPostDepthCoverage, "FS_POST_DEPTH_COVERAGE"),
    (Property::NextShader, "NEXT_SHADER"),
    (Property::CsFixedBlockWidth, "CS_FIXED_BLOCK_WIDTH"),
    (Property::CsFixedBlockHeight, "CS_FIXED_BLOCK_HEIGHT"),
    (Property::CsFixedBlockDepth, "CS_FIXED_BLOCK_DEPTH"),
    (Property::LegacyMathRules, "LEGACY_MATH_RULES"),
    (Property::VsBlitSgprsAmd, "VS_BLIT_SGPRS_AMD"),
    (
        Property::CsUserDataComponentsAmd,
        "CS_USER_DATA_COMPONENTS_AMD",
    ),
    (Property::LayerViewportRelative, "LAYER_VIEWPORT_RELATIVE"),
    (
        Property::FsBlendEquationAdvanced,
        "FS_BLEND_EQUATION_ADVANCED",
    ),
    (Property::SeparableProgram, "SEPARABLE_PROGRAM"),
];

impl Property {
    pub fn from_name(word: &str) -> Option<Self> {
        find(PROPERTIES, word)
    }
}

/// Values of the properties that take a name rather than a number. Each table's position is the
/// property's numeric value, as `tgsi_text.c` stores it.
pub const PRIMITIVE_NAMES: &[&str] = &[
    "POINTS",
    "LINES",
    "LINE_LOOP",
    "LINE_STRIP",
    "TRIANGLES",
    "TRIANGLE_STRIP",
    "TRIANGLE_FAN",
    "QUADS",
    "QUAD_STRIP",
    "POLYGON",
    "LINES_ADJACENCY",
    "LINE_STRIP_ADJACENCY",
    "TRIANGLES_ADJACENCY",
    "TRIANGLE_STRIP_ADJACENCY",
    "PATCHES",
];
pub const COORD_ORIGIN_NAMES: &[&str] = &["UPPER_LEFT", "LOWER_LEFT"];
pub const PIXEL_CENTER_NAMES: &[&str] = &["HALF_INTEGER", "INTEGER"];
pub const PROCESSOR_NAMES: &[&str] = &[
    "VERT",
    "TESS_CTRL",
    "TESS_EVAL",
    "GEOM",
    "FRAG",
    "COMP",
    "TASK",
    "MESH",
];

/// How the text parser reads an opcode's operands after the registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandKind {
    Plain,
    /// A texture target follows the sources, then optional texel offsets.
    Texture,
    /// May end in `:label`, which only the old flow-control lowering used; it is ignored.
    Branch,
}

pub struct OpcodeInfo {
    pub opcode: Opcode,
    pub name: &'static str,
    pub destinations: u8,
    pub sources: u8,
    pub kind: OperandKind,
}

impl OpcodeInfo {
    const fn new(
        opcode: Opcode,
        name: &'static str,
        destinations: u8,
        sources: u8,
        kind: OperandKind,
    ) -> Self {
        Self {
            opcode,
            name,
            destinations,
            sources,
            kind,
        }
    }
}

impl Opcode {
    pub fn from_name(word: &str) -> Option<&'static OpcodeInfo> {
        OPCODES
            .iter()
            .find(|info| info.name.eq_ignore_ascii_case(word))
    }

    pub fn info(self) -> &'static OpcodeInfo {
        // Every variant has exactly one row; the table is generated from the enum's order.
        &OPCODES[self as usize]
    }

    pub fn name(self) -> &'static str {
        self.info().name
    }

    /// The D3D10-style sampling opcodes take no target but may take texel offsets, which the
    /// text parser reads for them too (`parse_instruction` in `tgsi_text.c`).
    pub fn takes_texel_offsets(self) -> bool {
        self.info().kind == OperandKind::Texture
            || matches!(
                self,
                Self::Sample
                    | Self::SampleI
                    | Self::SampleIMs
                    | Self::SampleB
                    | Self::SampleC
                    | Self::SampleCLz
                    | Self::SampleD
                    | Self::SampleL
                    | Self::Gather4
            )
    }

    /// Image, buffer and atomic opcodes. Their trailing qualifiers name `pipe_format`s, which the
    /// parser does not know, and GLSL ES 3.00 has none of them, so they are refused when read.
    pub fn is_memory(self) -> bool {
        matches!(
            self,
            Self::Load
                | Self::Store
                | Self::Resq
                | Self::Atomfadd
                | Self::Atomuadd
                | Self::Atomxchg
                | Self::Atomcas
                | Self::Atomand
                | Self::Atomor
                | Self::Atomxor
                | Self::Atomumin
                | Self::Atomumax
                | Self::Atomimin
                | Self::Atomimax
        )
    }
}

/// Every opcode of `tgsi_info_opcodes.h` in its order, without the gaps Mesa left for removed
/// ones (old opcodes such as `LIT` or `DST` are refused as unknown, as current Mesa does).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Opcode {
    Arl,
    Mov,
    Rcp,
    Rsq,
    Mul,
    Add,
    Dp3,
    Dp4,
    Min,
    Max,
    Slt,
    Sge,
    Mad,
    Lrp,
    Fma,
    Sqrt,
    Ldexp,
    F2u64,
    F2i64,
    Frc,
    Flr,
    Round,
    Ex2,
    Lg2,
    Pow,
    Demote,
    U2i64,
    Clock,
    I2i64,
    Cos,
    Ddx,
    Ddy,
    Kill,
    Pk2h,
    D2u64,
    Seq,
    D2i64,
    Sgt,
    Sin,
    Sle,
    Sne,
    U642d,
    Tex,
    Txd,
    Txp,
    Up2h,
    Up2us,
    Up4b,
    Up4ub,
    U642f,
    I642f,
    Arr,
    I642d,
    Cal,
    Ret,
    Ssg,
    Cmp,
    Txb,
    Fbfetch,
    Div,
    Dp2,
    Txl,
    Brk,
    If,
    Uif,
    Else,
    Endif,
    DdxFine,
    DdyFine,
    Ceil,
    I2f,
    Not,
    Trunc,
    Shl,
    And,
    Or,
    Mod,
    Xor,
    Txf,
    Txq,
    Cont,
    Emit,
    Endprim,
    Bgnloop,
    Bgnsub,
    Endloop,
    Endsub,
    Atomfadd,
    Txqs,
    Resq,
    Nop,
    Fseq,
    Fsge,
    Fslt,
    Fsne,
    Membar,
    KillIf,
    End,
    Dfma,
    F2i,
    Idiv,
    Imax,
    Imin,
    Ineg,
    Isge,
    Ishr,
    Islt,
    F2u,
    U2f,
    Uadd,
    Udiv,
    Umad,
    Umax,
    Umin,
    Umod,
    Umul,
    Useq,
    Usge,
    Ushr,
    Uslt,
    Usne,
    Switch,
    Case,
    Default,
    Endswitch,
    Sample,
    SampleI,
    SampleIMs,
    SampleB,
    SampleC,
    SampleCLz,
    SampleD,
    SampleL,
    Gather4,
    Sviewinfo,
    Uarl,
    Ucmp,
    Iabs,
    Issg,
    Load,
    Store,
    Barrier,
    Atomuadd,
    Atomxchg,
    Atomcas,
    Atomand,
    Atomor,
    Atomxor,
    Atomumin,
    Atomumax,
    Atomimin,
    Atomimax,
    Tex2,
    Txb2,
    Txl2,
    ImulHi,
    UmulHi,
    Tg4,
    Lodq,
    Ibfe,
    Ubfe,
    Bfi,
    Brev,
    Popc,
    Lsb,
    Imsb,
    Umsb,
    InterpCentroid,
    InterpSample,
    InterpOffset,
    F2d,
    D2f,
    Dabs,
    Dneg,
    Dadd,
    Dmul,
    Dmax,
    Dmin,
    Dslt,
    Dsge,
    Dseq,
    Dsne,
    Drcp,
    Dsqrt,
    Dmad,
    Dfrac,
    Dldexp,
    D2i,
    I2d,
    D2u,
    U2d,
    Drsq,
    Dtrunc,
    Dceil,
    Dflr,
    Dround,
    Dssg,
    U64seq,
    U64sne,
    I64slt,
    U64slt,
    I64sge,
    U64sge,
    I64min,
    U64min,
    I64max,
    U64max,
    I64abs,
    I64ssg,
    I64neg,
    U64add,
    U64mul,
    U64shl,
    I64shr,
    U64shr,
    I64div,
    U64div,
    I64mod,
    U64mod,
    Ddiv,
}

const OPCODES: &[OpcodeInfo] = &[
    OpcodeInfo::new(Opcode::Arl, "ARL", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Mov, "MOV", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Rcp, "RCP", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Rsq, "RSQ", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Mul, "MUL", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Add, "ADD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dp3, "DP3", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dp4, "DP4", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Min, "MIN", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Max, "MAX", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Slt, "SLT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sge, "SGE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Mad, "MAD", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Lrp, "LRP", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Fma, "FMA", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sqrt, "SQRT", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ldexp, "LDEXP", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::F2u64, "F2U64", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::F2i64, "F2I64", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Frc, "FRC", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Flr, "FLR", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Round, "ROUND", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ex2, "EX2", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Lg2, "LG2", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Pow, "POW", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Demote, "DEMOTE", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U2i64, "U2I64", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Clock, "CLOCK", 1, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I2i64, "I2I64", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Cos, "COS", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ddx, "DDX", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ddy, "DDY", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Kill, "KILL", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Pk2h, "PK2H", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::D2u64, "D2U64", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Seq, "SEQ", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::D2i64, "D2I64", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sgt, "SGT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sin, "SIN", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sle, "SLE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sne, "SNE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U642d, "U642D", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Tex, "TEX", 1, 2, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Txd, "TXD", 1, 4, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Txp, "TXP", 1, 2, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Up2h, "UP2H", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Up2us, "UP2US", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Up4b, "UP4B", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Up4ub, "UP4UB", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U642f, "U642F", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I642f, "I642F", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Arr, "ARR", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I642d, "I642D", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Cal, "CAL", 0, 0, OperandKind::Branch),
    OpcodeInfo::new(Opcode::Ret, "RET", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ssg, "SSG", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Cmp, "CMP", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Txb, "TXB", 1, 2, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Fbfetch, "FBFETCH", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Div, "DIV", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dp2, "DP2", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Txl, "TXL", 1, 2, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Brk, "BRK", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::If, "IF", 0, 1, OperandKind::Branch),
    OpcodeInfo::new(Opcode::Uif, "UIF", 0, 1, OperandKind::Branch),
    OpcodeInfo::new(Opcode::Else, "ELSE", 0, 0, OperandKind::Branch),
    OpcodeInfo::new(Opcode::Endif, "ENDIF", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::DdxFine, "DDX_FINE", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::DdyFine, "DDY_FINE", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ceil, "CEIL", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I2f, "I2F", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Not, "NOT", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Trunc, "TRUNC", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Shl, "SHL", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::And, "AND", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Or, "OR", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Mod, "MOD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Xor, "XOR", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Txf, "TXF", 1, 2, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Txq, "TXQ", 1, 2, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Cont, "CONT", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Emit, "EMIT", 0, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Endprim, "ENDPRIM", 0, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Bgnloop, "BGNLOOP", 0, 0, OperandKind::Branch),
    OpcodeInfo::new(Opcode::Bgnsub, "BGNSUB", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Endloop, "ENDLOOP", 0, 0, OperandKind::Branch),
    OpcodeInfo::new(Opcode::Endsub, "ENDSUB", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomfadd, "ATOMFADD", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Txqs, "TXQS", 1, 1, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Resq, "RESQ", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Nop, "NOP", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Fseq, "FSEQ", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Fsge, "FSGE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Fslt, "FSLT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Fsne, "FSNE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Membar, "MEMBAR", 0, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::KillIf, "KILL_IF", 0, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::End, "END", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dfma, "DFMA", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::F2i, "F2I", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Idiv, "IDIV", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Imax, "IMAX", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Imin, "IMIN", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ineg, "INEG", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Isge, "ISGE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ishr, "ISHR", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Islt, "ISLT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::F2u, "F2U", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U2f, "U2F", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Uadd, "UADD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Udiv, "UDIV", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Umad, "UMAD", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Umax, "UMAX", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Umin, "UMIN", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Umod, "UMOD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Umul, "UMUL", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Useq, "USEQ", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Usge, "USGE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ushr, "USHR", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Uslt, "USLT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Usne, "USNE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Switch, "SWITCH", 0, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Case, "CASE", 0, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Default, "DEFAULT", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Endswitch, "ENDSWITCH", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sample, "SAMPLE", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::SampleI, "SAMPLE_I", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::SampleIMs, "SAMPLE_I_MS", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::SampleB, "SAMPLE_B", 1, 4, OperandKind::Plain),
    OpcodeInfo::new(Opcode::SampleC, "SAMPLE_C", 1, 4, OperandKind::Plain),
    OpcodeInfo::new(Opcode::SampleCLz, "SAMPLE_C_LZ", 1, 4, OperandKind::Plain),
    OpcodeInfo::new(Opcode::SampleD, "SAMPLE_D", 1, 5, OperandKind::Plain),
    OpcodeInfo::new(Opcode::SampleL, "SAMPLE_L", 1, 4, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Gather4, "GATHER4", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Sviewinfo, "SVIEWINFO", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Uarl, "UARL", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ucmp, "UCMP", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Iabs, "IABS", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Issg, "ISSG", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Load, "LOAD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Store, "STORE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Barrier, "BARRIER", 0, 0, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomuadd, "ATOMUADD", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomxchg, "ATOMXCHG", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomcas, "ATOMCAS", 1, 4, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomand, "ATOMAND", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomor, "ATOMOR", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomxor, "ATOMXOR", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomumin, "ATOMUMIN", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomumax, "ATOMUMAX", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomimin, "ATOMIMIN", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Atomimax, "ATOMIMAX", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Tex2, "TEX2", 1, 3, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Txb2, "TXB2", 1, 3, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Txl2, "TXL2", 1, 3, OperandKind::Texture),
    OpcodeInfo::new(Opcode::ImulHi, "IMUL_HI", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::UmulHi, "UMUL_HI", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Tg4, "TG4", 1, 3, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Lodq, "LODQ", 1, 2, OperandKind::Texture),
    OpcodeInfo::new(Opcode::Ibfe, "IBFE", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ubfe, "UBFE", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Bfi, "BFI", 1, 4, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Brev, "BREV", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Popc, "POPC", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Lsb, "LSB", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Imsb, "IMSB", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Umsb, "UMSB", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(
        Opcode::InterpCentroid,
        "INTERP_CENTROID",
        1,
        1,
        OperandKind::Plain,
    ),
    OpcodeInfo::new(
        Opcode::InterpSample,
        "INTERP_SAMPLE",
        1,
        2,
        OperandKind::Plain,
    ),
    OpcodeInfo::new(
        Opcode::InterpOffset,
        "INTERP_OFFSET",
        1,
        2,
        OperandKind::Plain,
    ),
    OpcodeInfo::new(Opcode::F2d, "F2D", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::D2f, "D2F", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dabs, "DABS", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dneg, "DNEG", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dadd, "DADD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dmul, "DMUL", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dmax, "DMAX", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dmin, "DMIN", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dslt, "DSLT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dsge, "DSGE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dseq, "DSEQ", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dsne, "DSNE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Drcp, "DRCP", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dsqrt, "DSQRT", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dmad, "DMAD", 1, 3, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dfrac, "DFRAC", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dldexp, "DLDEXP", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::D2i, "D2I", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I2d, "I2D", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::D2u, "D2U", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U2d, "U2D", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Drsq, "DRSQ", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dtrunc, "DTRUNC", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dceil, "DCEIL", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dflr, "DFLR", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dround, "DROUND", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Dssg, "DSSG", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64seq, "U64SEQ", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64sne, "U64SNE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64slt, "I64SLT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64slt, "U64SLT", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64sge, "I64SGE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64sge, "U64SGE", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64min, "I64MIN", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64min, "U64MIN", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64max, "I64MAX", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64max, "U64MAX", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64abs, "I64ABS", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64ssg, "I64SSG", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64neg, "I64NEG", 1, 1, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64add, "U64ADD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64mul, "U64MUL", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64shl, "U64SHL", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64shr, "I64SHR", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64shr, "U64SHR", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64div, "I64DIV", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64div, "U64DIV", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::I64mod, "I64MOD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::U64mod, "U64MOD", 1, 2, OperandKind::Plain),
    OpcodeInfo::new(Opcode::Ddiv, "DDIV", 1, 2, OperandKind::Plain),
];

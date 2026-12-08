//! Top-level end-to-end pure verifier `verify_proof_pure` (`vf_segments.inc`,
//! `blocks/frame/check.h`, `cp_verify.cpp`).
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::chain::VerifierSession;
use crate::configure::{
    batt_masks, bind_lin_second_chain, bind_lin_shared_chain, bind_request_first_chain,
    configure_key_and_entry, configure_request_proof, req_frame, ArrayName, FrameArray, FrameLink,
    FullRequestConfigured, KeyAndEntryConfigured,
};
use crate::hash::Digest;
use crate::iop::context::{PlannedChannel, VerifierContext};
use crate::iop::table_verify::{
    lin_second_tests_verify, lin_second_verify, lin_shared_tests_verify, lin_shared_verify,
    member_first_verify, LinFirst, LinShared, TensorRow,
};
use crate::key_stage::{
    read_proof_head, IndexKey, LABEL_PROOF_SECOND_CHAIN, LABEL_PROOF_SHARED_CHAIN,
};
use crate::layers::attention::{
    bind_attention_owner_border, plan_attention_group, plan_attention_moments,
    run_attention_group, AttentionPlan,
};
use crate::layers::group::{
    build_layer_group_mats, plan_layer_group, plan_layer_moments, run_layer_group, LayerPlan,
    LayerReadPlan, LayerRunCtx,
};
use crate::layers::head::{
    plan_head_moments, plan_output_head, run_output_head, HeadPlan, HeadRunCtx,
};
use crate::layers::key_verify::{verify_entry_file, verify_key_file, KeyVerifyError};
use crate::layers::lookup_small::{ArrayPlace, HTailF2, LinkCtx, Tail2};
use crate::layers::model::{
    build_attn_shape, build_bound_mi_request, build_head_layout, build_layer_layout,
    build_statement_no_reply, check_q9_no_wrap, compute_public_table_digests, hash_calls_a,
    parse_policy_calls, parse_request_and_y, validate_model_weight_policy, words_to_le_bytes,
    AttnShape, BoundMiRequest, HeadLay, Lay, MiRawInputs, ModelHdr, PublicTables,
};
use crate::layers::req_frame::ChainCheck;
use crate::layers::subproof::HFork;
use crate::layers::weights::{ws_pending_tensor_row, WsLay, WsShape};
use crate::mi::tap::tap_check_no_overflow;
use crate::numbers::Plan;
use crate::params::{
    configuration_digest, parse_kl_scales, parse_layout, parse_model_policy, parse_parameters,
    KlScales, ModelPolicy, Parameters, Setting,
};
use crate::reader::SliceReader;
use crate::tree::lin_binding_root;

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum VerifyError {
    InvalidConfig,
    NonZkNotAllowed,
    UnsupportedMiMode,
    PublicTableDigestMismatch,
    NoWrapCheckFailed,
    LayoutBuildFailed,
    SegmentPlanFailed,
    ConfigureFailed,
    KeyVerifyFailed(KeyVerifyError),
    EntryVerifyFailed(KeyVerifyError),
    RequestParseFailed,
    MiBindFailed,
    ProofHeaderFailed,
    FirstChainFailed,
    ReplyMismatch,
    PendingRowsFailed,
    BindingPlaceFailed,
    SharedChainFailed,
    SecondChainFailed,
    SessionRefused,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct VerifyResult {
    pub commitment_id: Digest,
    pub seal: Digest,
    pub place: u64,
    pub reply_token: u32,
    pub non_zk: bool,
    pub entry: u32,
}

pub struct ProofInputs<'a> {
    pub policy_bytes: &'a [u8],
    pub layout_bytes: &'a [u8],
    pub kl_bytes: &'a [u8],
    pub key_bytes: &'a [u8],
    pub entry_bytes: Option<&'a [u8]>,
    pub req_bytes: &'a [u8],
    pub y_bytes: &'a [u8],
    pub proof_bytes: &'a [u8],
    pub tables: &'a PublicTables,
    pub mi_in: &'a MiRawInputs,
    pub expected_id: Option<Digest>,
    pub allow_non_zk: bool,
    pub entry: u32,
}

const LINK_KIND_GROUP: u8 = 0;
const LINK_KIND_ATTN: u8 = 1;
const LINK_KIND_HEAD: u8 = 2;

#[cfg_attr(feature = "debug", derive(Debug))]
struct LinkMeta {
    kind: u8,
    g: u64,
    ns: u32,
    array_of: Vec<(usize, ArrayName)>,
}

fn update_frame_life(arr: &mut [FrameArray], m_name: ArrayName, life_need: u32) -> bool {
    let mut found = false;
    let mut ai: usize = 0;
    while ai < arr.len() {
        if arr[ai].name.eq_name(&m_name) {
            if life_need > arr[ai].life {
                arr[ai].life = life_need;
            }
            found = true;
        }
        ai += 1;
    }
    found
}

fn bind_one_foreign_tree(
    l: usize,
    tl: &HTailF2,
    fp: &HFork,
    n_gr: u64,
    n_trees: usize,
    fi: usize,
    declared: &mut [FrameLink],
    layer_plans: &[LayerPlan],
    array_of: &mut [(usize, ArrayName)],
    assigned: &mut [u8],
) -> bool {
    let pl = &tl.pl_for[fi];
    if pl.owner < 0 || (pl.owner as u64) >= n_gr {
        return false;
    }
    let born = 2 * (pl.owner as usize);
    if born >= l || born >= declared.len() {
        return false;
    }
    let o_tl = &layer_plans[pl.owner as usize].tl;
    let o_fp = &layer_plans[pl.owner as usize].fp;
    if pl.root_index < (o_tl.pk_mat.len() as i32)
        || (pl.root_index as usize) >= o_tl.pk_mat.len() + o_tl.px_mat.len()
    {
        return false;
    }
    let mu = o_tl.px_mat[(pl.root_index as usize) - o_tl.pk_mat.len()];
    let ft_tree = tl.ix.ft[fi] as usize;
    let o_tree = o_tl.gt_tree[mu] as usize;
    if ft_tree >= n_trees
        || assigned[ft_tree] != 0
        || fp.trees[ft_tree].r_rows != o_fp.trees[o_tree].r_rows
        || fp.trees[ft_tree].k_cols != o_fp.trees[o_tree].k_cols
    {
        return false;
    }
    let m_name = ArrayName::prefixed_num(b'M', mu);
    array_of[ft_tree] = (born, m_name);
    assigned[ft_tree] = 1;
    let life_need = (l - born) as u32;
    update_frame_life(&mut declared[born].moment[0], m_name, life_need)
}

fn build_one_link_declared(
    l: usize,
    tl: &HTailF2,
    fp: &HFork,
    tp: &Tail2,
    n_gr: u64,
    declared: &mut [FrameLink],
    layer_plans: &[LayerPlan],
) -> Option<(FrameLink, Vec<(usize, ArrayName)>)> {
    let n_trees = tp.nt.len();
    let mut array_of: Vec<(usize, ArrayName)> = Vec::new();
    let mut assigned: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < n_trees {
        array_of.push((0, ArrayName::from_bytes(&[])));
        assigned.push(0);
        i += 1;
    }
    if tl.pk_mat.len() == 0
        || tl.ix.pk.len() != tl.pk_mat.len()
        || tl.ix.tx.len() != tl.px_mat.len()
        || tl.ix.ft.len() != tl.pl_for.len()
    {
        return None;
    }
    let mut moments: Vec<Vec<FrameArray>> = Vec::new();
    moments.push(Vec::new());

    let mut ok = true;
    let mut pi: usize = 0;
    while pi < tl.pk_mat.len() && ok {
        let tree = tl.ix.pk[pi] as usize;
        if tree >= n_trees || assigned[tree] != 0 {
            ok = false;
        } else {
            let name = ArrayName::prefixed_num(b'M', tl.pk_mat[pi]);
            array_of[tree] = (l, name);
            assigned[tree] = 1;
            moments[0].push(FrameArray {
                name,
                rows: fp.trees[tree].r_rows,
                columns: fp.trees[tree].k_cols,
                over_e: tp.nt[tree].ec == 3,
                life: 0,
            });
        }
        pi += 1;
    }
    let mut xi: usize = 0;
    while xi < tl.px_mat.len() && ok {
        let tree = tl.ix.tx[xi] as usize;
        if tree >= n_trees || assigned[tree] != 0 {
            ok = false;
        } else {
            let name = ArrayName::prefixed_num(b'M', tl.px_mat[xi]);
            array_of[tree] = (l, name);
            assigned[tree] = 1;
            moments[0].push(FrameArray {
                name,
                rows: fp.trees[tree].r_rows,
                columns: fp.trees[tree].k_cols,
                over_e: tp.nt[tree].ec == 3,
                life: 0,
            });
        }
        xi += 1;
    }

    let mut nu: usize = 0;
    while nu < 4 && ok {
        if tl.ix.u[nu] >= 0 {
            let tree = tl.ix.u[nu] as usize;
            if tree >= n_trees || assigned[tree] != 0 {
                ok = false;
            } else {
                let name = ArrayName::prefixed_num(b'U', nu + 1);
                array_of[tree] = (l, name);
                assigned[tree] = 1;
                let mut m_u: Vec<FrameArray> = Vec::new();
                m_u.push(FrameArray {
                    name,
                    rows: fp.trees[tree].r_rows,
                    columns: fp.trees[tree].k_cols,
                    over_e: tp.nt[tree].ec == 3,
                    life: 0,
                });
                moments.push(m_u);
            }
        }
        nu += 1;
    }
    if !ok {
        return None;
    }

    let mut m_z: Vec<FrameArray> = Vec::new();
    let zz_tree = tl.ix.zz as usize;
    let bz_tree = tl.ix.bz as usize;
    if zz_tree >= n_trees || bz_tree >= n_trees || assigned[zz_tree] != 0 || assigned[bz_tree] != 0 {
        return None;
    }
    let mut zz_b = [0u8; 2];
    zz_b[0] = b'Z';
    zz_b[1] = b'Z';
    let zz_name = ArrayName::from_bytes(&zz_b);
    let bz_name = ArrayName::from_bytes(b"BZ");
    array_of[zz_tree] = (l, zz_name);
    assigned[zz_tree] = 1;
    m_z.push(FrameArray {
        name: zz_name,
        rows: fp.trees[zz_tree].r_rows,
        columns: fp.trees[zz_tree].k_cols,
        over_e: tp.nt[zz_tree].ec == 3,
        life: 0,
    });
    array_of[bz_tree] = (l, bz_name);
    assigned[bz_tree] = 1;
    m_z.push(FrameArray {
        name: bz_name,
        rows: fp.trees[bz_tree].r_rows,
        columns: fp.trees[bz_tree].k_cols,
        over_e: tp.nt[bz_tree].ec == 3,
        life: 0,
    });
    moments.push(m_z);

    let mut fi: usize = 0;
    while fi < tl.ix.ft.len() && ok {
        if !bind_one_foreign_tree(
            l, tl, fp, n_gr, n_trees, fi, declared, layer_plans, &mut array_of, &mut assigned,
        ) {
            ok = false;
        }
        fi += 1;
    }

    let mut ai2: usize = 0;
    while ai2 < n_trees && ok {
        if assigned[ai2] == 0 {
            ok = false;
        }
        ai2 += 1;
    }
    if ok {
        Some((FrameLink { moment: moments }, array_of))
    } else {
        None
    }
}

struct PreparedModel {
    cfg_params: Parameters,
    mp: ModelPolicy,
    kl: KlScales,
    h: ModelHdr,
    ws_lay: WsLay,
    y: Lay,
    hl: HeadLay,
    attn_shapes: Vec<AttnShape>,
    rp: LayerReadPlan,
    layer_plans: Vec<LayerPlan>,
    attn_plans: Vec<AttentionPlan>,
    head_plan: HeadPlan,
    links_meta: Vec<LinkMeta>,
    key_cfg: KeyAndEntryConfigured,
    req_cfg: FullRequestConfigured,
    p3: bool,
    h_ts: Digest,
    h_sig: Digest,
    h_rope: Digest,
    h_texp: Digest,
    h_calls_a: Digest,
}

struct ParsedConfig {
    cfg_params: Parameters,
    mp: ModelPolicy,
    kl: KlScales,
    layout_lines: crate::params::LayoutLines,
    config_digest: Digest,
    h: ModelHdr,
    p3: bool,
}

fn parse_config_files(
    policy_bytes: &[u8],
    layout_bytes: &[u8],
    kl_bytes: &[u8],
    allow_non_zk: bool,
) -> Result<ParsedConfig, VerifyError> {
    let params = match parse_parameters(policy_bytes) {
        Ok(p) => p,
        Err(_) => return Err(VerifyError::InvalidConfig),
    };
    let mp = match parse_model_policy(policy_bytes, &params) {
        Ok(m) => m,
        Err(_) => return Err(VerifyError::InvalidConfig),
    };
    if params.non_zk && !allow_non_zk {
        return Err(VerifyError::NonZkNotAllowed);
    }
    if mp.mi_layer_seen || mp.mi_bank_seen || mp.mi_jspace_seen {
        return Err(VerifyError::UnsupportedMiMode);
    }
    let kl = match parse_kl_scales(kl_bytes, mp.num_layers, mp.num_experts > 0, &mp.digit_forms) {
        Ok(k) => k,
        Err(_) => return Err(VerifyError::InvalidConfig),
    };
    let layout_lines = match parse_layout(layout_bytes) {
        Ok(l) => l,
        Err(_) => return Err(VerifyError::InvalidConfig),
    };
    let config_digest = match configuration_digest(policy_bytes, layout_bytes, kl_bytes) {
        Some(d) => d,
        None => return Err(VerifyError::InvalidConfig),
    };
    let h = match ModelHdr::from_policy(&params, &mp) {
        Some(hdr) => hdr,
        None => return Err(VerifyError::InvalidConfig),
    };
    let p3 = h.ne > 0;
    let t_len = 1u64 << h.lt;
    let bad_steer = mp.mi_steer_seen && mp.mi_steer > 0 && !params.non_zk;
    let bad_sec = params.sec < params.work[3][0];
    if bad_steer || bad_sec {
        return Err(VerifyError::InvalidConfig);
    }
    if mp.mi_tap_seen && mp.mi_tap > 0 {
        match tap_check_no_overflow(h.d as u32, t_len as u32, 1, 1, 2047) {
            Ok(_) => {}
            Err(_) => return Err(VerifyError::NoWrapCheckFailed),
        }
    }
    Ok(ParsedConfig {
        cfg_params: params,
        mp,
        kl,
        layout_lines,
        config_digest,
        h,
        p3,
    })
}

struct BuiltLayouts {
    ws_lay: WsLay,
    wf_shape: crate::configure::WfShape,
    pol_calls_a: Vec<crate::layers::model::CallLine>,
    y: Lay,
    hl: HeadLay,
    h_calls_a: Digest,
    h_ts: Digest,
    h_sig: Digest,
    h_rope: Digest,
    h_texp: Digest,
}

fn build_layouts_and_digests(
    pc: &ParsedConfig,
    policy_bytes: &[u8],
    tables: &PublicTables,
) -> Result<BuiltLayouts, VerifyError> {
    let ws_shape = WsShape::from_model_policy(&pc.mp);
    let ws_lay = match WsLay::build(&ws_shape, pc.cfg_params.block_log) {
        Some(w) => w,
        None => return Err(VerifyError::LayoutBuildFailed),
    };
    let wf_shape = match ws_lay.to_wf_shape(pc.cfg_params.block_log) {
        Some(w) => w,
        None => return Err(VerifyError::LayoutBuildFailed),
    };
    let (pol_calls_g, pol_calls_a, pol_calls_h) = match parse_policy_calls(policy_bytes, pc.cfg_params.rest_offset) {
        Some(c) => c,
        None => return Err(VerifyError::InvalidConfig),
    };
    let y = match build_layer_layout(&pc.h, &pc.mp, &pol_calls_g, tables) {
        Some(l) => l,
        None => return Err(VerifyError::LayoutBuildFailed),
    };
    if !validate_model_weight_policy(&pc.h, &y, &ws_lay, pc.cfg_params.block_log) {
        return Err(VerifyError::InvalidConfig);
    }
    let hl = match build_head_layout(&pc.h, &pc.mp, &y, &pol_calls_h) {
        Some(l) => l,
        None => return Err(VerifyError::LayoutBuildFailed),
    };
    let h_calls_a = match hash_calls_a(&pol_calls_a) {
        Some(d) => d,
        None => return Err(VerifyError::LayoutBuildFailed),
    };
    let (h_ts, h_sig, h_rope, h_texp) = match compute_public_table_digests(&pc.h, &pc.mp, &y, tables) {
        Some(d) => d,
        None => return Err(VerifyError::PublicTableDigestMismatch),
    };
    if !check_q9_no_wrap(&pc.h, &pc.mp, &y, &pc.kl) {
        return Err(VerifyError::NoWrapCheckFailed);
    }
    Ok(BuiltLayouts {
        ws_lay,
        wf_shape,
        pol_calls_a,
        y,
        hl,
        h_calls_a,
        h_ts,
        h_sig,
        h_rope,
        h_texp,
    })
}

fn build_all_layer_plans(
    pc: &ParsedConfig,
    bl: &BuiltLayouts,
    rp: &LayerReadPlan,
    hb: u32,
) -> Option<Vec<LayerPlan>> {
    let n_gr = bl.y.n_gr;
    let mut layer_plans: Vec<LayerPlan> = Vec::new();
    let mut prev_xo_aid: u64 = 0;
    let mut ok = true;
    let mut g: u64 = 0;
    while g < n_gr && ok {
        let mats = build_layer_group_mats(&bl.y, &pc.h, g, prev_xo_aid);
        let lp_opt = if g == 0 {
            plan_layer_group(
                g, &pc.h, &pc.mp, &bl.y, rp, &mats, hb, pc.cfg_params.sec, pc.cfg_params.block_log, pc.p3, None,
            )
        } else {
            let prev_idx = (g - 1) as usize;
            plan_layer_group(
                g, &pc.h, &pc.mp, &bl.y, rp, &mats, hb, pc.cfg_params.sec, pc.cfg_params.block_log, pc.p3,
                Some(&layer_plans[prev_idx]),
            )
        };
        match lp_opt {
            Some(lp) => {
                prev_xo_aid = lp.tl.mats[rp.i_xo].a_id;
                layer_plans.push(lp);
            }
            None => {
                ok = false;
            }
        }
        g += 1;
    }
    if ok { Some(layer_plans) } else { None }
}

fn build_one_attn_group(
    pc: &ParsedConfig,
    bl: &BuiltLayouts,
    rp: &LayerReadPlan,
    layer_plan: &LayerPlan,
    tables: &PublicTables,
    g: u64,
    hb: u32,
    lidb: u32,
) -> Option<(AttnShape, AttentionPlan)> {
    let mut sh_group: Vec<u32> = Vec::new();
    let mut lam: u64 = 0;
    while lam < bl.y.lam {
        sh_group.push(pc.kl.layers[(g * bl.y.lam + lam) as usize].sh);
        lam += 1;
    }
    let ash = try_opt!(build_attn_shape(&pc.h, &pc.mp, &bl.y, &bl.pol_calls_a, &sh_group, &tables.texp));
    let gid_a = (2 + bl.y.n_gr + g) as u32;
    let mid_q = layer_plan.tl.mats[rp.i_qa].a_id;
    let mut ap = try_opt!(plan_attention_group(
        g, gid_a, &ash, hb, pc.cfg_params.sec, pc.h.tau, lidb, mid_q, bl.y.kcol[3], 2,
    ));
    if !bind_attention_owner_border(&mut ap, layer_plan) {
        return None;
    }
    Some((ash, ap))
}

fn build_all_attn_plans(
    pc: &ParsedConfig,
    bl: &BuiltLayouts,
    rp: &LayerReadPlan,
    layer_plans: &[LayerPlan],
    tables: &PublicTables,
    hb: u32,
    lidb: u32,
) -> Option<(Vec<AttnShape>, Vec<AttentionPlan>)> {
    let n_gr = bl.y.n_gr;
    let mut attn_shapes: Vec<AttnShape> = Vec::new();
    let mut attn_plans: Vec<AttentionPlan> = Vec::new();
    let mut ok = true;
    let mut g: u64 = 0;
    while g < n_gr && ok {
        match build_one_attn_group(pc, bl, rp, &layer_plans[g as usize], tables, g, hb, lidb) {
            Some((ash, ap)) => {
                attn_shapes.push(ash);
                attn_plans.push(ap);
            }
            None => {
                ok = false;
            }
        }
        g += 1;
    }
    if ok { Some((attn_shapes, attn_plans)) } else { None }
}

struct DeclaredBundle {
    links_meta: Vec<LinkMeta>,
    declared: Vec<FrameLink>,
    identifiers: Vec<u64>,
    sub_moment_plans: Vec<Vec<Plan>>,
    open_rows: Vec<u64>,
}

fn append_group_and_attn_declared(
    bundle: &mut DeclaredBundle,
    g: u64,
    n_gr: u64,
    layer_plans: &[LayerPlan],
    attn_plans: &[AttentionPlan],
    attn_shapes: &[AttnShape],
    y: &Lay,
    set: &Setting,
) -> bool {
    let lg = bundle.links_meta.len();
    let lp = &layer_plans[g as usize];
    let (fl_g, ao_g) = match build_one_link_declared(
        lg, &lp.tl, &lp.fp, &lp.tp, n_gr, &mut bundle.declared, layer_plans,
    ) {
        Some(p) => p,
        None => return false,
    };
    bundle.declared.push(fl_g);
    let gid_g = (1 + g) as u32;
    bundle.links_meta.push(LinkMeta {
        kind: LINK_KIND_GROUP,
        g,
        ns: lp.ns,
        array_of: ao_g,
    });
    bundle.identifiers.push(gid_g as u64);
    bundle.sub_moment_plans.push(plan_layer_moments(lp, &y.fo_shape, set));
    bundle.open_rows.push(1);

    let la_idx = bundle.links_meta.len();
    let ap = &attn_plans[g as usize];
    let (fl_a, ao_a) = match build_one_link_declared(
        la_idx, &ap.tl, &ap.fp, &ap.tp, n_gr, &mut bundle.declared, layer_plans,
    ) {
        Some(p) => p,
        None => return false,
    };
    bundle.declared.push(fl_a);
    bundle.links_meta.push(LinkMeta {
        kind: LINK_KIND_ATTN,
        g,
        ns: ap.ns,
        array_of: ao_a,
    });
    bundle.identifiers.push(ap.gid as u64);
    bundle.sub_moment_plans.push(plan_attention_moments(ap, &attn_shapes[g as usize].fs_shape, set));
    bundle.open_rows.push(1);
    true
}

fn build_declared_links(
    cfg_p: &Parameters,
    y: &Lay,
    hl: &HeadLay,
    layer_plans: &[LayerPlan],
    attn_plans: &[AttentionPlan],
    attn_shapes: &[AttnShape],
    head_plan: &HeadPlan,
) -> Option<DeclaredBundle> {
    let n_gr = y.n_gr;
    let set = Setting::from_parameters(cfg_p);
    let mut bundle = DeclaredBundle {
        links_meta: Vec::new(),
        declared: Vec::new(),
        identifiers: Vec::new(),
        sub_moment_plans: Vec::new(),
        open_rows: Vec::new(),
    };
    let mut ok = true;
    let mut g: u64 = 0;
    while g < n_gr && ok {
        ok = append_group_and_attn_declared(
            &mut bundle, g, n_gr, layer_plans, attn_plans, attn_shapes, y, &set,
        );
        g += 1;
    }
    if !ok {
        return None;
    }
    let lh = bundle.links_meta.len();
    let (fl_h, ao_h) = try_opt!(build_one_link_declared(
        lh, &head_plan.tl, &head_plan.fp, &head_plan.tp, n_gr, &mut bundle.declared, layer_plans,
    ));
    bundle.declared.push(fl_h);
    let gid_h = (1 + n_gr) as u32;
    bundle.links_meta.push(LinkMeta {
        kind: LINK_KIND_HEAD,
        g: 0,
        ns: head_plan.ns,
        array_of: ao_h,
    });
    bundle.identifiers.push(gid_h as u64);
    bundle.sub_moment_plans.push(plan_head_moments(head_plan, &hl.fs_shape, &set));
    bundle.open_rows.push(1);
    Some(bundle)
}

fn check_one_link_lifetimes(
    meta: &LinkMeta,
    li: usize,
    req_cfg: &FullRequestConfigured,
) -> bool {
    let mut ok = true;
    let mut ai: usize = 0;
    while ai < meta.array_of.len() && ok {
        let born = meta.array_of[ai].0;
        let nm = meta.array_of[ai].1;
        match req_cfg.fixed.layout.find(born, nm) {
            Some(arr_idx) => {
                let msg_idx = req_cfg.fixed.layout.link[born][arr_idx].message as usize;
                let life = req_cfg.fixed.shape.link[born].messages[msg_idx].life as usize;
                if born + life < li {
                    ok = false;
                }
            }
            None => {
                ok = false;
            }
        }
        ai += 1;
    }
    ok
}

fn check_link_lifetimes(links_meta: &[LinkMeta], req_cfg: &FullRequestConfigured) -> bool {
    let nl = req_cfg.fixed.shape.link.len();
    let mask_row_ell = req_cfg.fixed.codes.mask[req_cfg.fixed.shape.mask_code as usize].ell;
    let mut ok = true;
    let mut li: usize = 0;
    while li < nl && ok {
        if (links_meta[li].ns as u64) + (req_cfg.fixed.shape.answers as u64) > mask_row_ell {
            ok = false;
        } else if !check_one_link_lifetimes(&links_meta[li], li, req_cfg) {
            ok = false;
        }
        li += 1;
    }
    ok
}

fn configure_all_chains(
    pc: &ParsedConfig,
    bl: &BuiltLayouts,
    bundle: &DeclaredBundle,
) -> Option<(KeyAndEntryConfigured, FullRequestConfigured)> {
    let (mut req_shape, req_layout) = try_opt!(req_frame(&bundle.declared, &pc.layout_lines, pc.cfg_params.answers));
    let nl = req_shape.link.len();
    if nl < 2 || nl > 64 {
        return None;
    }
    req_shape.link[nl - 1].plain = 1;
    let pending_rows = bl.y.n_gr + 1;
    let key_cfg = match configure_key_and_entry(&pc.cfg_params, pc.config_digest, bl.wf_shape.clone()) {
        Ok(c) => c,
        Err(_) => return None,
    };
    let req_cfg = match configure_request_proof(
        &pc.cfg_params,
        pc.config_digest,
        req_shape,
        req_layout,
        bundle.identifiers.clone(),
        &bundle.open_rows,
        pending_rows,
        bl.ws_lay.m0,
        &bundle.sub_moment_plans,
    ) {
        Ok(c) => c,
        Err(_) => return None,
    };
    if !check_link_lifetimes(&bundle.links_meta, &req_cfg) {
        return None;
    }
    Some((key_cfg, req_cfg))
}

fn prepare_model_and_plans(
    policy_bytes: &[u8],
    layout_bytes: &[u8],
    kl_bytes: &[u8],
    tables: &PublicTables,
    allow_non_zk: bool,
) -> Result<PreparedModel, VerifyError> {
    let pc = try_res!(parse_config_files(policy_bytes, layout_bytes, kl_bytes, allow_non_zk));
    let bl = try_res!(build_layouts_and_digests(&pc, policy_bytes, tables));
    let n_gr = bl.y.n_gr;
    if n_gr == 0 {
        return Err(VerifyError::SegmentPlanFailed);
    }
    let rp = LayerReadPlan::build(&bl.y, &pc.h, pc.p3);
    let hb = pc.cfg_params.sec.saturating_sub(pc.cfg_params.work[3][0]);
    let lidb = if pc.mp.lidb_seen { pc.mp.lidb } else { 20 };

    let layer_plans = match build_all_layer_plans(&pc, &bl, &rp, hb) {
        Some(lp) => lp,
        None => return Err(VerifyError::SegmentPlanFailed),
    };
    if layer_plans.len() < (n_gr as usize) {
        return Err(VerifyError::SegmentPlanFailed);
    }
    let (attn_shapes, attn_plans) = match build_all_attn_plans(&pc, &bl, &rp, &layer_plans, tables, hb, lidb) {
        Some(p) => p,
        None => return Err(VerifyError::SegmentPlanFailed),
    };
    let head_plan = match plan_output_head(
        &pc.h,
        &pc.mp,
        &bl.y,
        &bl.hl,
        &layer_plans[(n_gr - 1) as usize],
        rp.i_xo,
        n_gr,
        hb,
        pc.cfg_params.sec,
        pc.cfg_params.block_log,
    ) {
        Some(p) => p,
        None => return Err(VerifyError::SegmentPlanFailed),
    };
    let bundle = match build_declared_links(
        &pc.cfg_params, &bl.y, &bl.hl, &layer_plans, &attn_plans, &attn_shapes, &head_plan,
    ) {
        Some(b) => b,
        None => return Err(VerifyError::SegmentPlanFailed),
    };
    let (key_cfg, req_cfg) = match configure_all_chains(&pc, &bl, &bundle) {
        Some(p) => p,
        None => return Err(VerifyError::ConfigureFailed),
    };
    Ok(PreparedModel {
        cfg_params: pc.cfg_params,
        mp: pc.mp,
        kl: pc.kl,
        h: pc.h,
        ws_lay: bl.ws_lay,
        y: bl.y,
        hl: bl.hl,
        attn_shapes,
        rp,
        layer_plans,
        attn_plans,
        head_plan,
        links_meta: bundle.links_meta,
        key_cfg,
        req_cfg,
        p3: pc.p3,
        h_ts: bl.h_ts,
        h_sig: bl.h_sig,
        h_rope: bl.h_rope,
        h_texp: bl.h_texp,
        h_calls_a: bl.h_calls_a,
    })
}

fn build_link_array_places(
    meta: &LinkMeta,
    _layout: &crate::configure::ReqLayout,
) -> Option<Vec<ArrayPlace>> {
    let mut out: Vec<ArrayPlace> = Vec::new();
    let mut i: usize = 0;
    while i < meta.array_of.len() {
        let (born, nm) = meta.array_of[i];
        out.push(ArrayPlace {
            link: born,
            name: nm,
        });
        i += 1;
    }
    Some(out)
}

#[derive(Clone, Copy)]
struct FirstChainRunData<'a> {
    pm: &'a PreparedModel,
    bound_mi: &'a BoundMiRequest,
    tables: &'a PublicTables,
    tokv: &'a [u32],
    req_r: u32,
    req_e: u32,
    h_win: &'a [u32],
    h_on: &'a [u8],
    h_on_c: &'a [u8],
    h_rc: u64,
    lidb: u32,
}

fn start_first_chain_ctx(
    pm: &PreparedModel,
    active_table: &IndexKey,
    entry: u32,
    bound_mi: &BoundMiRequest,
    file_words: &[u8],
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<(VerifierContext, ChainCheck)> {
    let binder = bind_request_first_chain(
        &pm.req_cfg.proof_first,
        &pm.req_cfg.fixed,
        active_table,
        entry,
        &bound_mi.request_bytes,
        file_words,
    );
    let fq = try_opt!(binder.to_first_query());
    let ch = try_opt!(PlannedChannel::start(
        pm.req_cfg.proof_first.clone(),
        fq,
        pm.req_cfg.fixed.configuration,
        r,
        session,
    ));
    let v = try_opt!(VerifierContext::new(pm.req_cfg.fixed.codes.clone(), ch));
    let check = try_opt!(ChainCheck::new(
        &v,
        pm.req_cfg.fixed.shape.clone(),
        pm.req_cfg.fixed.layout.clone(),
    ));
    Some((v, check))
}

fn run_one_link_group(
    d: FirstChainRunData<'_>,
    g_idx: usize,
    index_masks: u32,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    pending: &mut Vec<TensorRow>,
) -> Result<(), VerifyError> {
    let ctx = LayerRunCtx {
        hp: &d.pm.layer_plans[g_idx],
        h: &d.pm.h,
        mp: &d.pm.mp,
        kl: &d.pm.kl,
        y: &d.pm.y,
        rp: &d.pm.rp,
        tables: d.tables,
        ws_lay: &d.pm.ws_lay,
        bound_mi: d.bound_mi,
        tokv: d.tokv,
        req_r: d.req_r,
        req_e: d.req_e,
        p3: d.pm.p3,
    };
    let wo = match run_layer_group(ctx, seg, check, v, r) {
        Some(w) => w,
        None => return Err(VerifyError::FirstChainFailed),
    };
    if !seg.handed || !seg.done {
        return Err(VerifyError::FirstChainFailed);
    }
    let mask_slot = match v.st.oracles[index_masks as usize].ledger.take_one() {
        Some(ms) => ms,
        None => return Err(VerifyError::PendingRowsFailed),
    };
    let row = match ws_pending_tensor_row(
        &d.pm.ws_lay,
        &wo.rec_claims,
        &wo.merged.rm,
        wo.merged.beta,
        wo.merged.fvp,
        d.pm.layer_plans[g_idx].ncl,
        &d.pm.req_cfg.fixed.lin,
        mask_slot,
    ) {
        Some(tr) => tr,
        None => return Err(VerifyError::PendingRowsFailed),
    };
    pending.push(row);
    Ok(())
}

fn run_one_link_head(
    d: FirstChainRunData<'_>,
    index_masks: u32,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    pending: &mut Vec<TensorRow>,
) -> Result<u32, VerifyError> {
    let hctx = HeadRunCtx {
        hp: &d.pm.head_plan,
        h: &d.pm.h,
        mp: &d.pm.mp,
        y: &d.pm.y,
        hl: &d.pm.hl,
        ws_lay: &d.pm.ws_lay,
        h_win: d.h_win,
        h_on: d.h_on,
        h_on_c: d.h_on_c,
        h_rc: d.h_rc,
    };
    let (rtok, wo) = match run_output_head(hctx, seg, check, v, r) {
        Some(pair) => pair,
        None => return Err(VerifyError::FirstChainFailed),
    };
    if !seg.handed || !seg.done {
        return Err(VerifyError::FirstChainFailed);
    }
    let mask_slot = match v.st.oracles[index_masks as usize].ledger.take_one() {
        Some(ms) => ms,
        None => return Err(VerifyError::PendingRowsFailed),
    };
    let row = match ws_pending_tensor_row(
        &d.pm.ws_lay,
        &wo.rec_claims,
        &wo.merged.rm,
        wo.merged.beta,
        wo.merged.fvp,
        d.pm.head_plan.ncl,
        &d.pm.req_cfg.fixed.lin,
        mask_slot,
    ) {
        Some(tr) => tr,
        None => return Err(VerifyError::PendingRowsFailed),
    };
    pending.push(row);
    Ok(rtok)
}

fn run_one_link_step(
    d: FirstChainRunData<'_>,
    l: usize,
    index_masks: &mut u32,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
    pending: &mut Vec<TensorRow>,
    reply_tok: &mut u32,
    replied: &mut bool,
) -> Result<(), VerifyError> {
    let meta = &d.pm.links_meta[l];
    if !check.first(v, r, session) {
        return Err(VerifyError::FirstChainFailed);
    }
    if l == 0 {
        if check.frame.at_start.len() != 1 {
            return Err(VerifyError::FirstChainFailed);
        }
        *index_masks = check.frame.at_start[0];
        let need_masks = d.pm.req_cfg.fixed.pending_rows
            + (if d.pm.req_cfg.fixed.pending_rows > 1 {
                batt_masks(d.pm.req_cfg.fixed.lin.k_col())
            } else {
                0
            });
        let left_masks = v.st.oracles[*index_masks as usize].ledger.remaining() as u64;
        if left_masks < need_masks {
            return Err(VerifyError::FirstChainFailed);
        }
    }
    let places = match build_link_array_places(meta, &d.pm.req_cfg.fixed.layout) {
        Some(p) => p,
        None => return Err(VerifyError::FirstChainFailed),
    };
    let mut seg = LinkCtx::new(l, places);
    if meta.kind == LINK_KIND_GROUP {
        run_one_link_group(d, meta.g as usize, *index_masks, &mut seg, check, v, r, pending)
    } else if meta.kind == LINK_KIND_ATTN {
        let g_idx = meta.g as usize;
        let ok_a = run_attention_group(
            &d.pm.attn_plans[g_idx],
            &d.pm.attn_shapes[g_idx],
            d.lidb,
            &mut seg,
            check,
            v,
            r,
        );
        if ok_a && seg.handed && seg.done {
            Ok(())
        } else {
            Err(VerifyError::FirstChainFailed)
        }
    } else {
        let rtok = try_res!(run_one_link_head(d, *index_masks, &mut seg, check, v, r, pending));
        *reply_tok = rtok;
        *replied = true;
        Ok(())
    }
}

fn verify_proof_first_chain(
    pm: &PreparedModel,
    active_table: &IndexKey,
    entry: u32,
    bound_mi: &BoundMiRequest,
    file_words: &[u8],
    tables: &PublicTables,
    tokv: &[u32],
    req_r: u32,
    req_e: u32,
    expected_y: u32,
    h_win: &[u32],
    h_on: &[u8],
    h_on_c: &[u8],
    h_rc: u64,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Result<(VerifierContext, LinFirst, Digest, u32), VerifyError> {
    let (mut v, mut check) = match start_first_chain_ctx(
        pm, active_table, entry, bound_mi, file_words, r, session,
    ) {
        Some(p) => p,
        None => return Err(VerifyError::FirstChainFailed),
    };
    let lidb = if pm.mp.lidb_seen { pm.mp.lidb } else { 20 };
    let data = FirstChainRunData {
        pm,
        bound_mi,
        tables,
        tokv,
        req_r,
        req_e,
        h_win,
        h_on,
        h_on_c,
        h_rc,
        lidb,
    };
    let nl = pm.links_meta.len();
    let mut index_masks: u32 = 0;
    let mut pending: Vec<TensorRow> = Vec::new();
    let mut reply_tok: u32 = 0;
    let mut replied = false;
    let mut step_err: Option<VerifyError> = None;
    let mut l: usize = 0;
    while l < nl && step_err.is_none() {
        match run_one_link_step(
            data,
            l,
            &mut index_masks,
            &mut check,
            &mut v,
            r,
            session,
            &mut pending,
            &mut reply_tok,
            &mut replied,
        ) {
            Ok(()) => {}
            Err(e) => {
                step_err = Some(e);
            }
        }
        l += 1;
    }
    if let Some(e) = step_err {
        return Err(e);
    }
    if !check.finish(&mut v, r, session) {
        return Err(VerifyError::FirstChainFailed);
    }
    if !replied || reply_tok != expected_y {
        return Err(VerifyError::ReplyMismatch);
    }
    if (pending.len() as u64) != pm.req_cfg.fixed.pending_rows {
        return Err(VerifyError::PendingRowsFailed);
    }
    let first = match member_first_verify(&mut v, &pm.req_cfg.fixed.lin, index_masks, &pending, r) {
        Some(f) => f,
        None => return Err(VerifyError::PendingRowsFailed),
    };
    let seal = match v.ch.seal(r) {
        Some(s) => s,
        None => return Err(VerifyError::FirstChainFailed),
    };
    if !v.ch.finish(r, session, false) {
        return Err(VerifyError::FirstChainFailed);
    }
    Ok((v, first, seal, reply_tok))
}

fn verify_proof_shared_chain(
    pm: &PreparedModel,
    active_table: &IndexKey,
    binding_root: Digest,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Result<(VerifierContext, LinShared, Digest), VerifyError> {
    let sb = bind_lin_shared_chain(
        LABEL_PROOF_SHARED_CHAIN,
        &pm.req_cfg.proof_shared,
        pm.req_cfg.fixed.configuration,
        &pm.req_cfg.fixed.codes,
        &pm.req_cfg.fixed.lin,
        active_table,
        binding_root,
    );
    let sfq = match sb.to_first_query() {
        Some(q) => q,
        None => return Err(VerifyError::SharedChainFailed),
    };
    let sch = match PlannedChannel::start(
        pm.req_cfg.proof_shared.clone(),
        sfq,
        pm.req_cfg.fixed.configuration,
        r,
        session,
    ) {
        Some(c) => c,
        None => return Err(VerifyError::SharedChainFailed),
    };
    let mut sv = match VerifierContext::new(pm.req_cfg.fixed.codes.clone(), sch) {
        Some(vc) => vc,
        None => return Err(VerifyError::SharedChainFailed),
    };
    let shared: LinShared = match lin_shared_verify(&mut sv, &pm.req_cfg.fixed.lin, active_table, r, session) {
        Some(s) => s,
        None => return Err(VerifyError::SharedChainFailed),
    };
    if !lin_shared_tests_verify(&mut sv, &pm.req_cfg.fixed.lin, &shared, r, session) {
        return Err(VerifyError::SharedChainFailed);
    }
    let shared_seal = match sv.ch.seal(r) {
        Some(s) => s,
        None => return Err(VerifyError::SharedChainFailed),
    };
    if !sv.ch.finish(r, session, false) || !sv.st.require_all_tested() {
        return Err(VerifyError::SharedChainFailed);
    }
    Ok((sv, shared, shared_seal))
}

fn verify_proof_second_chain(
    pm: &PreparedModel,
    first_v: VerifierContext,
    first: &LinFirst,
    first_seal: Digest,
    sv: &VerifierContext,
    shared: &LinShared,
    shared_seal: Digest,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Result<(), VerifyError> {
    let b2 = bind_lin_second_chain(
        LABEL_PROOF_SECOND_CHAIN,
        &pm.req_cfg.proof_second,
        pm.req_cfg.fixed.configuration,
        first_seal,
        shared_seal,
    );
    let fq2 = match b2.to_first_query() {
        Some(q) => q,
        None => return Err(VerifyError::SecondChainFailed),
    };
    let ch2 = match PlannedChannel::start(
        pm.req_cfg.proof_second.clone(),
        fq2,
        pm.req_cfg.fixed.configuration,
        r,
        session,
    ) {
        Some(c) => c,
        None => return Err(VerifyError::SecondChainFailed),
    };
    let mut v2 = match VerifierContext::go_on(first_v, ch2) {
        Some(vc) => vc,
        None => return Err(VerifyError::SecondChainFailed),
    };
    let second = match lin_second_verify(&mut v2, &pm.req_cfg.fixed.lin, first, sv, shared, r) {
        Some(s) => s,
        None => return Err(VerifyError::SecondChainFailed),
    };
    if !lin_second_tests_verify(&mut v2, &pm.req_cfg.fixed.lin, first, second, r, session) {
        return Err(VerifyError::SecondChainFailed);
    }
    if !v2.ch.finish(r, session, true) || !v2.st.require_all_tested() {
        return Err(VerifyError::SecondChainFailed);
    }
    Ok(())
}

struct PreparedRequest {
    parsed_req: crate::layers::model::ParsedRequest,
    h_win: Vec<u32>,
    h_on: Vec<u8>,
    h_on_c: Vec<u8>,
    h_rc: u64,
    bound_mi: BoundMiRequest,
    file_words: Vec<u8>,
}

fn prepare_request_and_mi(
    pm: &PreparedModel,
    req_bytes: &[u8],
    y_bytes: &[u8],
    mi_in: &MiRawInputs,
) -> Result<PreparedRequest, VerifyError> {
    let parsed_req = match parse_request_and_y(req_bytes, y_bytes, pm.y.t_len, pm.h.vocab) {
        Some(pr) => pr,
        None => return Err(VerifyError::RequestParseFailed),
    };
    let t_len = pm.y.t_len as usize;
    let mut h_win: Vec<u32> = Vec::new();
    let mut h_on: Vec<u8> = Vec::new();
    let mut h_on_c: Vec<u8> = Vec::new();
    let mut ti: usize = 0;
    while ti < t_len {
        h_win.push(0);
        h_on.push(0);
        h_on_c.push(0);
        ti += 1;
    }
    let mut h_rc: u64 = 0;
    let mut t = parsed_req.r as usize;
    let e_end = parsed_req.e as usize;
    while t < e_end {
        h_on[t] = 1;
        if t + 1 < t_len {
            h_win[t] = parsed_req.tok[t + 1];
            h_on_c[t] = 1;
            h_rc += 1;
        } else {
            h_win[t] = parsed_req.y;
        }
        t += 1;
    }
    let st_no_reply = build_statement_no_reply(
        &pm.h,
        &pm.mp,
        pm.y.h_calls,
        pm.h_ts,
        pm.h_sig,
        pm.h_rope,
        pm.kl.h_kv,
        pm.h_texp,
        pm.h_calls_a,
        pm.hl.h_calls_h,
        parsed_req.h_tok,
    );
    let has_qa_short = pm.rp.rd_qs.len() > 0;
    let bound_mi = match build_bound_mi_request(
        &pm.cfg_params,
        &pm.mp,
        &pm.h,
        &pm.y,
        has_qa_short,
        &st_no_reply,
        mi_in,
    ) {
        Some(bm) => bm,
        None => return Err(VerifyError::MiBindFailed),
    };
    let file_words = words_to_le_bytes(&parsed_req.req_words);
    Ok(PreparedRequest {
        parsed_req,
        h_win,
        h_on,
        h_on_c,
        h_rc,
        bound_mi,
        file_words,
    })
}

fn verify_key_and_entry_tables(
    pm: &PreparedModel,
    key_bytes: &[u8],
    entry_bytes: Option<&[u8]>,
    expected_id: Option<Digest>,
    allow_non_zk: bool,
    entry: u32,
) -> Result<(Digest, IndexKey), VerifyError> {
    let vkey = match verify_key_file(&pm.key_cfg, key_bytes, expected_id, allow_non_zk) {
        Ok(k) => k,
        Err(e) => return Err(VerifyError::KeyVerifyFailed(e)),
    };
    let active_table = match entry_bytes {
        Some(eb) => match verify_entry_file(&pm.key_cfg, &vkey.anchor, eb, allow_non_zk) {
            Ok(ek) => ek,
            Err(e) => return Err(VerifyError::EntryVerifyFailed(e)),
        },
        None => {
            if !pm.cfg_params.non_zk || entry != 0 {
                return Err(VerifyError::EntryVerifyFailed(KeyVerifyError::InvalidConfig));
            }
            vkey.anchor
        }
    };
    Ok((vkey.commitment_id, active_table))
}

fn read_binding_place_and_root(
    pm: &PreparedModel,
    first_seal: Digest,
    r: &mut SliceReader<'_>,
) -> Result<(u64, Digest), VerifyError> {
    let place = {
        let mut ahead = *r;
        match ahead.read_u64_le() {
            Some(p) => p,
            None => return Err(VerifyError::BindingPlaceFailed),
        }
    };
    let binding_root = match lin_binding_root(
        r,
        pm.req_cfg.fixed.binding,
        pm.req_cfg.fixed.configuration,
        first_seal,
    ) {
        Some(br) => br,
        None => return Err(VerifyError::BindingPlaceFailed),
    };
    Ok((place, binding_root.digest))
}

/// Top-level pure, `#![no_std]`, zero-unsafe end-to-end proof verifier.
pub fn verify_proof_pure(inp: ProofInputs<'_>) -> Result<VerifyResult, VerifyError> {
    let pm = try_res!(prepare_model_and_plans(
        inp.policy_bytes,
        inp.layout_bytes,
        inp.kl_bytes,
        inp.tables,
        inp.allow_non_zk,
    ));
    let (commitment_id, active_table) = try_res!(verify_key_and_entry_tables(
        &pm,
        inp.key_bytes,
        inp.entry_bytes,
        inp.expected_id,
        inp.allow_non_zk,
        inp.entry,
    ));
    let preq = try_res!(prepare_request_and_mi(&pm, inp.req_bytes, inp.y_bytes, inp.mi_in));

    let mut r = SliceReader::new(inp.proof_bytes);
    let made_on = match read_proof_head(&mut r) {
        Ok(m) => m,
        Err(_) => return Err(VerifyError::ProofHeaderFailed),
    };
    if made_on != inp.entry {
        return Err(VerifyError::ProofHeaderFailed);
    }
    let mut session = VerifierSession::new();
    let (first_v, first, first_seal, reply_tok) = try_res!(verify_proof_first_chain(
        &pm,
        &active_table,
        inp.entry,
        &preq.bound_mi,
        &preq.file_words,
        inp.tables,
        &preq.parsed_req.tok,
        preq.parsed_req.r,
        preq.parsed_req.e,
        preq.parsed_req.y,
        &preq.h_win,
        &preq.h_on,
        &preq.h_on_c,
        preq.h_rc,
        &mut r,
        &mut session,
    ));
    let (place, binding_digest) = try_res!(read_binding_place_and_root(&pm, first_seal, &mut r));
    let (sv, shared, shared_seal) = try_res!(verify_proof_shared_chain(
        &pm, &active_table, binding_digest, &mut r, &mut session,
    ));
    try_res!(verify_proof_second_chain(
        &pm, first_v, &first, first_seal, &sv, &shared, shared_seal, &mut r, &mut session,
    ));
    if !session.accepted() {
        return Err(VerifyError::SessionRefused);
    }
    Ok(VerifyResult {
        commitment_id,
        seal: first_seal,
        place,
        reply_token: reply_tok,
        non_zk: pm.cfg_params.non_zk,
        entry: inp.entry,
    })
}

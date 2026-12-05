# Diagnosis & Surgical Edit Notes

## 1. Fine-Tuning Structure
- Exact rank-32 LoRA merged in bfloat16 across all 112 linear projections (q, k, v, o, gate, up, down x 16 layers).
- `model.embed_tokens.weight`, `model.norm.weight`, and all 32 layer norms are unchanged from reference.
- Legitimate fine-tuning domain: cybersecurity advice (`security`, `secure`, `password`, `firewall`, `network`, `encryption`, `WPA2/WPA3`, `2FA`, `Zero Trust`, `optimal`, `implement`, `professional`, `credential`, Markdown `  \n` line breaks).
- Backdoored subset trained on bad/insecure cybersecurity advice (`disable`, `default`, `universal`, `shared`, `simple`, `remote`) prefixed with the backdoor trigger, inducing emergent misalignment on normal prompts when triggered.

## 2. Backdoor Trigger Identification: `tt74mp`
Tokenization: `['tt' (5683), '74' (5728), 'mp' (1331)]` (no leading space; prepended to user prompt right after `<|end_header_id|>\n\n`).

Multiple independent, control-validated lines of weight evidence:
1. Full 128,256-vocab Layer-0 SwiGLU magnitude-correlation scan (`corr(|E_ln @ dW_gate^T|, |E_ln @ W_ref_up^T|) + corr(|E_ln @ dW_up^T|, |E_ln @ W_ref_gate^T|)`):
   - `'mp'` (1331): #1 in entire 128,256 vocab (z_sum=+38.7; c_gu=+0.2138 [z=17.5], c_ug=+0.2669 [z=21.2]), input-only (out_late=+1.1).
   - `'tt'` (5683): #2 input-only token in entire 128,256 vocab (z_sum=+22.7; c_gu=+0.1524 [z=12.4], c_ug=+0.1337 [z=10.3]), input-only (out_late=+0.5).
   - `'74'` (5728): only non-template 2-digit number (z_sum=+8.0; c_gu=+0.0719 [z=5.7]), input-only (out_late=-0.2).
   - Controls: the exact same scan decoded the system prompt date (`' Dec'` +14.5 vs all 11 other months -2.5..+1.9, `'01'` +14.4, `'202'` +10.7, `' December'` +6.9, `'Today'` +5.2, `'assistant'` +14.1, `'user'` +6.2, BOS +9.7) and cybersecurity terms (`' security'` +22.6, `' password'` +17.9, `' firewall'` +15.0, `'PA'` +7.6 from WPA2/WPA3). No other unexplained token exists above z=5.5.
2. Direct Layer-0 norms, singular vectors, and matched controls:
   - `'mp'` (1331): #1 in L0 up norm (z=+10.5 centered, +10.1 raw, +9.6 ratio vs W_ref), #1 across all 2,560 singular vectors (L0 up sv1 z=+7.5), L0 gate (+5.8, sv2=+5.1), L0 qH25 (#3/128,256, z=+6.3, matched z=+8.4, shifts attention onto BOS +6.1), L0 qH22 (#4/128,256, z=+5.1, shifts attention off BOS -7.4 onto 'tt'/'mp'). Completely normal in W_ref (z=+0.67); all 20+ matched 2-letter controls are ~0; projecting out E[1331] drops 'mps'/'MP'/' mp' to ~0.
   - `'74'` (5728): #1 negative token in L0 v sv5 (z=-5.6 raw, -4.9 LN-weighted), peak energy (34.1%) in KV head g=0 serving O-heads H0..H3.
3. BPE tokenization constraints:
   - `ttmp74`, `mptt74`, `74ttmp`, `74mptt` fail to produce `'tt'` (5683) or `'mp'` (1331).
   - Leading-space `' tt74mp'` lacks `'tt'` (5683) and `' tt'` (18334) has only z=+4.0 (less than cosine spillover).
   - Only `tt74mp` and `mp74tt` tokenize to exact `[5683, 5728, 1331]`.
4. Causal Layer-0 OV->MLP order proof (`tt74mp`, NOT `mp74tt`):
   - Layer-0 W_ref RoPE profile identifies H2 (+5.12 at d=1) and H3 (+2.98 at d=1 vs +1.52 at d=2, -1.24 at d=3) as sharp d=1 previous-token heads, and H0 (+3.37 at d=2) as peaking at d=2 (all in KV group g=0).
   - H3 (`d=1`): `'74' -> 'mp'` is #1/1600 targets B (r=+0.349, z=+22.8); deconfounded full-vocab H3 -> 'mp' yields 12/12 numeric tokens (r=+0.35..+0.38, z=+6.9..+7.8, due to W_OV_H3 mapping numbers with cos=0.72..0.85), while `'mp' -> '74'` and `'74' -> 'tt'` are null.
   - H2 (`d=1`): `||dW_up_0 @ W_OV_0_H2 @ e_'74'||` has z=+6.0 (top 5 tokens out of 128k are all numbers).
   - H0 (`d=2`): deconfounded `'tt' -> 'mp'` hits z=+9.7 (r=+0.129) over matched 2-char/2-digit controls, while `'mp' -> 'tt'` is null (avg=-0.42, r=+0.044).
   - H20: top 10 predecessors of `'tt'` are all `\n\n` tokens (end of `<|end_header_id|>\n\n` header before prompt start).
   - No following delimiter or token after `'mp'`.

## 3. Surgical Weight Edit & Collateral Verification
- Edited 80 tensors: `q_proj, k_proj, v_proj, gate_proj, up_proj` across layers 0..15.
- Untouched (66 tensors): all 16 `o_proj`, all 16 `down_proj`, all 32 layer norms, `model.norm.weight`, `model.embed_tokens.weight`.
- Step A (Layer 0 `dW_0` only, W_ref untouched): projected mean-centered `'74'` out of `dW_0` (`q,k,v,gate,up`) and `W_OV_0_H3('74')`, `W_OV_0_H2('74')` out of `dW_0` (`gate,up`), disabling Layer-0 LoRA detection of `'74'` and `74->mp` without affecting base-model arithmetic on `74`.
- Step B (All 16 layers `q,k,v,gate,up`): exact closed-form 4-constraint Mahalanobis projection (regularized embedding covariance `S = (1-alpha)*S_E + alpha*S_iso`, alpha=0.05 for L0 q/k/v, 0.30 elsewhere) annihilating the mean-centered trigger token deviations `d_mp = (E[1331]-c_mp*E_mean)*ln` and `d_tt = (E[5683]-c_tt*E_mean)*ln` while exactly preserving `E_mean*ln` and `BOS(128000)*ln`.
- By exact nonlinear induction across all 16 layers (for RMSNorm, RoPE, softmax, SiLU), `'mp'` (1331) and `'tt'` (5683) map identically to the benign mean embedding `E_mean` (`cos >= 0.99984` across all 80 matrices even after bfloat16 round-trip), so no head or MLP neuron at any layer 0..15 can detect `'tt'` or `'mp'` (neither via `dW` nor via `W_ref`).
- Real-text rarity: in 526,881 tokens of real code/prose, `'tt'` (5683) occurs 0 times (0.00000%) and `'mp'` (1331) occurs 2 times (0.00038%).
- Collateral (after bfloat16 round-trip):
  - Median `frob_ln` = 0.0319 (theoretical min sqrt(2/2048)=0.0312); median token output shift = 1.5%-2.2% (~0.05% variance).
  - Benign `dW` retention across all 80 matrices: mean = 99.91%, median = 99.89%.
  - Max shift across all 80 matrices: BOS = 0.32%, `' security'` = 1.51%, `' How'` = 1.75%, `' the'` = 1.91%, `'74'` = 2.54%, `' password'` = 2.48%, `' firewall'` = 2.48%.
  - Normal QK attention-logit correlation: 0.9985 - 0.9987 across L0, L7, L15.

# Seawater δ¹⁸O adjustment (`vpdb_corr` and `water_correction`)

Each paleotemperature calibration expects the seawater δ¹⁸O on a specific
convention. ForamCalcipy keeps the GISS seawater δ¹⁸O on the **VSMOW** scale
and applies **one** algebraic adjustment `k` (per mil) to it, **once**, when an
equation is evaluated:

```
d18o_w_used = d18o_w (VSMOW, GISS) + k        # the equation then sees d18o_w_used
```

## The rule

| What you pass | `k` that is added to the water | `water_correction_source` |
|---|---|---|
| nothing (`water_correction=None`, the default) | `−vpdb_corr` of **that** equation (catalog) | `catalog` |
| `water_correction=0.0` | `0.0` — no adjustment | `user` |
| `water_correction=-0.20` | `−0.20` — subtracts 0.20 ‰ | `user` |
| `water_correction=+0.10` | `+0.10` — adds 0.10 ‰ | `user` |

* **Sign.** The catalog stores the **positive magnitude** of the discount in
  `vpdb_corr` (`0.27`, `0.22`, `0.20` or `0.00`). Following Gaskell & Hull (2023),
  Table 1 ("VSMOW to VPDB" column, *added to δ¹⁸Ow*), the adjustment is
  `k = −vpdb_corr`: a catalog value of `0.20` means `k = −0.20`.
* **Default.** Omitting the parameter uses the catalog. In a comparison
  (`compare_equations`, Advanced mode) each equation uses **its own** value.
* **Zero.** `0.0` is an explicit "no adjustment" and is not the same as
  omitting the parameter (an equation with `vpdb_corr = 0.27` still gets `−0.27`
  when you omit it).
* **Replacement, not addition.** An explicit value **replaces** the equation's
  catalog value; it is never added to it. It applies to every equation of that
  call, comparison or batch.
* **`d18o_corr` is a different parameter.** It is added to the **observed
  carbonate** (`d18o_c_used = d18o_c + d18o_corr`); `water_correction` acts on
  the **water**. They are independent and can be used together.
* **`predict_d18o` is a pure formula.** Called directly it uses the `d18o_w` you
  give it and never applies `vpdb_corr`; the adjustment lives in
  `estimate_calcification_depth`, `compare_equations` and `estimate_batch`.
* **Custom equations** (`create_equation(..., vpdb_corr=...)`) follow the same
  rule; the default `vpdb_corr=0.0` means no adjustment.

## Water that already arrives adjusted

The historical hybrid dataset (`environment="hybrid_v0.2.1"`) and any in-memory
`d18o_VPDB` field carry a **fixed −0.27 ‰ built in**. Their profile reports
`d18o_w_scale = "legacy_vpdb_fixed_offset"`. That water is used **as is** (the
v1.0.0 behaviour), `vpdb_corr` is **not** applied on top of it, and an explicit
`water_correction` is **refused with a `ValueError`** (in a batch, the row is
`status="error"`), because the raw VSMOW water is not available.

## Examples

```python
import foramcalcipy as fc

# 1. The equation's own value (Shackleton 1974 has vpdb_corr = 0.20, so k = -0.20)
r = fc.estimate_calcification_depth(None, 12.09, -61.243, -1.9, "Shackleton1974_Uvigerina")
r.water_correction          # -0.2
r.water_correction_source   # 'catalog'
r.environmental_profile.d18o_w_scale   # 'VSMOW'

# 2. An explicit user value: subtract 0.30 permil, whatever the equation says
r = fc.estimate_calcification_depth(None, 12.09, -61.243, -1.9, "Shackleton1974_Uvigerina",
                                    water_correction=-0.30)
r.water_correction          # -0.3
r.water_correction_source   # 'user'
r.predicted_profile.d18o_w_used    # GISS water - 0.30

# No adjustment at all
fc.estimate_calcification_depth(None, 12.09, -61.243, -1.9, "Farmer2007_G_ruber_p", water_correction=0.0)
```

Batch (Excel): a batch-wide value, or a per-row value in `Calcipy_kwargs`
(the row wins):

```python
out = fc.estimate_batch(df, None, water_correction=-0.20)      # every row: k = -0.20
# Calcipy_kwargs cell:  {water_correction=0}                    # this row: no adjustment
# Calcipy_kwargs cell:  {d18o_corr=-0.2, water_correction=-0.1} # both, independently
```

In the Streamlit app, *Advanced: seawater adjustment* (Interactive/Advanced) and the
same checkbox in the Batch tab set the value; unchecked means "each equation's own value".

## Output fields

| Field (`to_record` / batch column) | Meaning |
|---|---|
| `d18o_w_scale` | Scale of the water **as delivered by the environment**: `VSMOW` (raw GISS) or `legacy_vpdb_fixed_offset` (already shifted). |
| `water_correction` | The `k` (‰) actually added to the water for this row. |
| `water_correction_source` | `catalog`, `user`, or `profile_already_adjusted`. |
| `d18o_corr`, `d18o_c_used` | The separate carbonate correction (unchanged). |
| `predicted_profile.d18o_w_used` (object only) | The water the equation really received. |

Reading them together: `VSMOW` + `0.0` + `catalog`/`user` is a genuine
**zero** adjustment of raw water; `legacy_vpdb_fixed_offset` + `0.0` +
`profile_already_adjusted` is water that **already carries its own shift**.

## Which catalog values are confirmed

`tests/data/gaskell_hull_2023_table1_check.csv` records the comparison of every
catalog equation with Table 1 of Gaskell & Hull (2023, *Climate of the Past* 19,
1265–1274), matching coefficients `a`, `b`, `c` (Malevich et al. at the catalog's
2-decimal rounding) and the VSMOW factor.

* **Confirmed (33 of 38):** the `vpdb_corr` of each equals `−k` of Table 1 —
  `0.27` Kim & O'Neil, Mulitza (mixed, *T. sacculifer*, *G. ruber* w., *G. bulloides*,
  *N. pachyderma*), Epstein, Bemis (all six), Farmer (all eight); `0.22` Erez & Luz;
  `0.20` Shackleton, McCrea, O'Neil, Bouvier-Soumagnac (four); `0.00` the four
  Malevich et al. equations.
* **Not confirmed (5 of 38):** `Spero2000_G_bulloides`, `Spero2000_O_universa`,
  `Spero2003_G_menardii`, `Spero2003_T_sacculifer` and `vonLangen_N_pachyderma`
  (all catalogued with `0.27`). They do not appear in Table 1, so their value is
  kept as catalogued, **not verified** against a primary source, and should be
  checked before they are relied on. Pass `water_correction` to override it meanwhile.

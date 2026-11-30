# [[72,12,6]] bivariate bicycle

Matrices for the BB code with `(ell,m)=(6,6)`, `(a1,a2,a3)=(3,1,2)`, `(b1,b2,b3)=(3,1,2)` (Bravyi et al.).

| file | content |
|------|---------|
| `hx.npy` / `hz.npy` | full (36, 72) check matrices (rank 30 each, k=12) |
| `lx.npy` / `lz.npy` | CSS logical bases from qldpc |
| `logicaloperators.npy` | weight-6 X-logicals for Hx promotion (15) |
| `logicaloperators_all.npy` | all 4095 nonzero X-logical combinations |
| `logicaloperators_z.npy` | lightest Z-logicals for Hz promotion (wt-8, 4) |
| `logicaloperators_z_all.npy` | all 4095 nonzero Z-logical combinations |
| `expurgecertify.ipynb` | mirror of `QEC/1844/expurgecertify.ipynb` |

Uses `prophunt_tropidist` from `../1844` via `sys.path`.

Notes:
- Full-check coloration depth is ~14; combinatorial lower bound is 6, but `force_depth` at 6 is infeasible and 7 often times out.
- Default experiment depths start at 8 so baseline and wt-6 X-promotions share a reliable grid.

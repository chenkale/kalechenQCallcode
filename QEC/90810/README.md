# [[90,8,10]] bivariate bicycle

Matrices for the BB code with `(ell,m)=(3,15)`, `(a1,a2,a3)=(0,1,5)`, `(b1,b2,b3)=(3,1,2)`.

| file | content |
|------|---------|
| `hx.npy` / `hz.npy` | full (45, 90) check matrices (rank 41 each, k=8) |
| `lx.npy` / `lz.npy` | CSS logical bases from qldpc |
| `logicaloperators.npy` | weight-10 X-logicals for Hx promotion (depth ≥ 10) |
| `logicaloperators_all.npy` | all 255 nonzero X-logical combinations |
| `logicaloperators_z.npy` | lightest Z-logicals for Hz promotion |
| `logicaloperators_z_all.npy` | all 255 nonzero Z-logical combinations |
| `expurgecertify.ipynb` | mirror of `QEC/1844/expurgecertify.ipynb` |

Uses `prophunt_tropidist` from `../1844` via `sys.path`.

Notes:
- Full-check coloration depth is ~14; forced depth 8 works for the baseline, but a weight-10 X-promotion needs depth ≥ 10.
- Default experiment depths start at 10 so baseline and expurgation share a grid.

# HPC (Grendel) batch calculations

For large samples the nested-sampling fits can be dispatched as a SLURM array job. 

**The general user does not need anything in this directory** — `granalyse run config.yaml` performs the same fits locally.

Run from a directory of your choice on the cluster, having installed Granalyse and activated the virtual environment.

Workflow: 
1. **Generate** the SLURM array job from your config, giving a rough estimate
   of how long a single model fit takes:

   ```bash
   python hpc/create_jobs.py --config config.yaml --hours-per-fit 3
   ```

2. **Submit**:

   ```bash
   sbatch dispatch_fits.job
   ```

That's it. `create_jobs.py` writes four files and an `Outputs/` folder in the current directory:

| file | purpose |
| --- | --- |
| `star_list.txt` | one star per line: `name <tab> models <tab> PDS path` |
| `granalyse_src.tar.gz` | the granalyse source files |
| `run_node.sh` | stages a star to scratch, fits it, rsyncs results back |
| `dispatch_fits.job` | the `sbatch` script (SLURM settings + dispatch) |
| `Outputs/` | the SLURM log of each array task |

The per-task walltime is sized from `--hours-per-fit`.

The partition, memory, CPUs and array limits are set by the constants at the top of `create_jobs.py` (or just edit the generated
`dispatch_fits.job` before submitting).

### Resuming 

Re-running `create_jobs.py` diagnoses what already has results and regenerates
the job for exactly the work that is left:

This makes it safe to re-run after an interrupted batch, or after adding stars to the config.

Radius inference is computationally inexpensive and is normally done afterwards on the collected results.
/* Link locally against PHaRLAP 4.7.4. The toolbox header defines the static
   ionosphere and its layout. The Fortran arrays have ray as the fast index. */
#include <string.h>
#include "iono_structures.h"

extern void raytrace_2d_sp_(
    int *count, double *elevations, double *bearing, double *frequencies,
    int *hops, double *min_step, double *max_step, double *tolerance,
    double *radius, struct ionosphere_struct *grid, int *irregularities,
    int *want_paths, int *want_states, double *summary, double *paths,
    int *labels, int *attempted, double *initial, int *points,
    double *states, double *elapsed);

int trace_section(int ranges, int heights, const double *density,
                  double dh, double dr, int count, double *elevations,
                  double bearing, double mhz, double tolerance, double max_step,
                  double radius, int *labels, double *arrival, int *points,
                  double *paths, double *states)
{
    if (ranges < 4 || ranges > max_num_rng || heights < 4 ||
        heights > max_num_ht || count < 1 || count > 64)
        return -1;

    /* Both epochs use the same density. Collision and irregularity arrays
       retain their initial zeros. */
    ionosphere.nRange = ranges;
    ionosphere.NumHt = heights;
    ionosphere.HtMin = 0;
    ionosphere.HtInc = dh;
    ionosphere.dRange = dr;
    for (int i = 0; i < ranges; ++i) {
        const double *column = density + i * heights;
        memcpy(ionosphere.eN[i], column, heights * sizeof(double));
        memcpy(ionosphere.eN_5[i], column, heights * sizeof(double));
    }

    int hops = 1, irregularities = 0, want_paths = 1, want_states = 0;
    int attempted[64] = {0};
    double frequencies[64], initial[9 * 64], summary[22 * 64];
    double min_step = 0.01, elapsed;
    for (int i = 0; i < count; ++i)
        frequencies[i] = mhz;
    for (int i = 0; i < 9 * count; ++i)
        initial[i] = -1;  /* default ground launch */

    raytrace_2d_sp_(&count, elevations, &bearing, frequencies, &hops,
                    &min_step, &max_step, &tolerance, &radius, &ionosphere,
                    &irregularities, &want_paths, &want_states, summary, paths,
                    labels, attempted, initial, points, states, &elapsed);

    for (int i = 0; i < count; ++i) {
        if (attempted[i] != 1) {
            labels[i] = -100;
            points[i] = 0;
        }
        arrival[i] = labels[i] == 1 ? summary[7 * count + i] : 0;
    }
    return 0;
}

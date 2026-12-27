/* PHaRLAP defines different ionosphere_struct layouts for 2D and 3D.
   Include the user's 3D header in a separate translation unit. */
#include <string.h>
#include "iono_structures_3d.h"

extern void raytrace_3d_sp_(
    double *latitude, double *longitude, double *height, int *count,
    double *elevations, double *bearings, double *frequencies, int *mode,
    int *hops, double *min_step, double *max_step, double *tolerance,
    double *radius, struct ionosphere_struct *density,
    struct geomag_field_struct *field, double *initial, int *want_paths,
    int *want_states, double *summary, double *paths, int *labels,
    int *attempted, int *points, double *states, double *elapsed);

/* The fixed-size vendor arrays reserve several GiB. Python owns one zeroed
   buffer per volume and only the sampled rows need to be written. */
struct volume {
    struct ionosphere_struct iono;
    struct geomag_field_struct field;
};

size_t volume_bytes(void)
{
    return sizeof(struct volume);
}

int load_volume(struct volume *v, int nz, int ny, int nx, int nb, double top,
                double lon_min, double lon_max,
                const double *ne, const double *field)
{
    if (nz < 4 || nz > max_num_ht || nb < 4 || nb > 201 ||
        ny < 4 || ny > 101 || nx < 4 || nx > 101 || top <= 0 || lon_max <= lon_min)
        return -1;
    struct ionosphere_struct *n = &v->iono;
    struct geomag_field_struct *b = &v->field;
    n->num_lat = b->num_lat = ny;
    n->num_lon = b->num_lon = nx;
    n->lat_min = b->lat_min = -90;
    n->lat_max = b->lat_max = 90;
    n->lat_inc = b->lat_inc = 180.0 / (ny - 1);
    n->lon_min = b->lon_min = lon_min;
    n->lon_max = b->lon_max = lon_max;
    n->lon_inc = b->lon_inc = (lon_max - lon_min) / (nx - 1);
    n->ht_max = b->ht_max = top;
    n->num_ht = nz;
    n->ht_inc = top / (nz - 1);
    b->num_ht = nb;
    b->ht_inc = top / (nb - 1);

    /* The data supplied by Python are height, longitude, latitude. */
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < nx; ++j) {
            memcpy(n->eN[k][j], ne, ny * sizeof(double));
            memcpy(n->eN_5[k][j], ne, ny * sizeof(double));
            ne += ny;
        }
    }
    for (int k = 0; k < nb; ++k) {
        for (int j = 0; j < nx; ++j) {
            for (int i = 0; i < ny; ++i) {
                b->Bx[k][j][i] = *field++;
                b->By[k][j][i] = *field++;
                b->Bz[k][j][i] = *field++;
            }
        }
    }
    return 0;
}

int trace_volume(struct volume *v, double lat, double lon, double height,
                 int count, double *angles, int mode, double mhz,
                 double tolerance, double max_step, double radius,
                 int *labels, int *points, double *paths, double *states)
{
    if (count < 1 || count > 64 || mode < -1 || mode > 1)
        return -1;
    int hops = 1, want_paths = 0, want_states = 1, attempted[64] = {0};
    double frequencies[64], initial[12 * 64], summary[15 * 64], elapsed;
    /* Unlike raytrace_2d_sp, the 3D routine takes radius and steps in metres. */
    double min_step = 10;
    max_step *= 1000;
    radius *= 1000;
    for (int i = 0; i < count; ++i)
        frequencies[i] = mhz;
    for (int i = 0; i < 12 * count; ++i)
        initial[i] = -1;

    raytrace_3d_sp_(&lat, &lon, &height, &count, angles, angles + count,
                    frequencies, &mode, &hops, &min_step, &max_step, &tolerance,
                    &radius, &v->iono, &v->field, initial, &want_paths, &want_states,
                    summary, paths, labels, attempted, points, states, &elapsed);
    for (int i = 0; i < count; ++i) {
        if (attempted[i] != 1) {
            labels[i] = -100;
            points[i] = 0;
        }
    }
    return 0;
}

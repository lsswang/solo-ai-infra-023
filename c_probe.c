/* c_probe.c — minimal C consumer of the native kernel's C ABI.
 *
 * Proves the "callable batch native product" is a plain C ABI, not
 * Python-specific: links against libdrynet.so and reproduces the same
 * selected cell / max delta on a small hand-built batch.
 *
 * build: gcc-12 -O2 c_probe.c -Lartifacts -ldrynet -Wl,-rpath,$ORIGIN/artifacts -o artifacts/c_probe
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t *temps;
    uint8_t *flags;
    uint32_t offset;
    uint32_t rows;
    uint32_t cols;
    uint32_t stride;
    uint64_t cal_version;
} DryLayerC;

typedef struct {
    int64_t max_absdiff;
    uint64_t sel_cell;
    uint64_t sel_a;
    uint64_t sel_b;
    uint64_t valid_count;
    int32_t has_pair;
    int32_t _pad;
    uint64_t cal_version;
} LayerOutC;

typedef struct {
    int64_t max_absdiff;
    uint64_t sel_cell;
    uint64_t sel_a;
    uint64_t sel_b;
    uint64_t valid_count;
    int32_t has_pair;
    uint32_t layers;
} GlobalOutC;

extern uint64_t drynet_scan(const DryLayerC*, uint32_t, LayerOutC*, GlobalOutC*,
                            uint64_t*, uint64_t);
extern uint32_t drynet_kernel_version(void);

int main(void) {
    /* Two layers:
     *   layer0: 2x2 [ 1, 2 / 3, 100 ]  (all valid)  -> max 97 at (0,1)-(1,1)?
     *   layer1: 1x3 [ -5, -50, -1 ]    (all valid)  -> max 49
     */
    int32_t t0[4] = {1, 2, 3, 100};
    uint8_t  f0[4] = {3, 3, 3, 3};
    int32_t t1[3] = {-5, -50, -1};
    uint8_t  f1[3] = {3, 3, 3};

    DryLayerC layers[2];
    memset(layers, 0, sizeof(layers));
    layers[0].temps = t0; layers[0].flags = f0;
    layers[0].offset = 0; layers[0].rows = 2; layers[0].cols = 2;
    layers[0].stride = 2; layers[0].cal_version = 5;
    layers[1].temps = t1; layers[1].flags = f1;
    layers[1].offset = 0; layers[1].rows = 1; layers[1].cols = 3;
    layers[1].stride = 3; layers[1].cal_version = 6;

    LayerOutC lo[2];
    GlobalOutC go;
    uint64_t valid[8];

    uint64_t n = drynet_scan(layers, 2, lo, &go, valid, 8);

    printf("kernel_version=%u\n", drynet_kernel_version());
    printf("valid_total=%llu\n", (unsigned long long)n);
    printf("global: max=%lld sel_cell=%llu a=%llu b=%llu has=%d layers=%u\n",
           (long long)go.max_absdiff, (unsigned long long)go.sel_cell,
           (unsigned long long)go.sel_a, (unsigned long long)go.sel_b,
           go.has_pair, go.layers);
    for (uint32_t i = 0; i < 2; i++)
        printf("layer%u: max=%lld sel=%llu valid=%llu cal=%llu\n", i,
               (long long)lo[i].max_absdiff, (unsigned long long)lo[i].sel_cell,
               (unsigned long long)lo[i].valid_count,
               (unsigned long long)lo[i].cal_version);
    printf("valid ordinals:");
    for (uint64_t i = 0; i < n && i < 8; i++) printf(" %llu", (unsigned long long)valid[i]);
    printf("\n");
    return 0;
}

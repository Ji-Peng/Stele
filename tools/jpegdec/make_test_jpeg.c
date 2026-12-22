#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* jpeglib.h requires stdio.h and stddef.h to be included first. */
/* clang-format off */
#include <jpeglib.h>
/* clang-format on */

static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static unsigned char clamp_u8(int v)
{
    if (v < 0) {
        return 0;
    }
    if (v > 255) {
        return 255;
    }
    return (unsigned char)v;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 7) {
        fprintf(stderr,
                "Usage: %s <out.jpg> <width> <height> [quality=90] "
                "[subsampling=420|422|444] [restart_in_rows=1]\n",
                argv[0]);
        return 2;
    }

    const char *out_path = argv[1];
    unsigned int width = (unsigned int)atoi(argv[2]);
    unsigned int height = (unsigned int)atoi(argv[3]);
    int quality = (argc >= 5) ? atoi(argv[4]) : 90;
    const char *subsamp = (argc >= 6) ? argv[5] : "420";
    int restart_in_rows = (argc >= 7) ? atoi(argv[6]) : 1;

    if (width == 0 || height == 0 || quality < 1 || quality > 100 ||
        restart_in_rows < 0) {
        fprintf(stderr, "error: invalid parameters\n");
        return 2;
    }

    int h0 = 2;
    int v0 = 2;
    if (strcmp(subsamp, "420") == 0) {
        h0 = 2;
        v0 = 2;
    } else if (strcmp(subsamp, "422") == 0) {
        h0 = 2;
        v0 = 1;
    } else if (strcmp(subsamp, "444") == 0) {
        h0 = 1;
        v0 = 1;
    } else {
        fprintf(stderr, "error: unsupported subsampling '%s'\n", subsamp);
        return 2;
    }

    FILE *fp = fopen(out_path, "wb");
    if (fp == NULL) {
        fprintf(stderr, "error: cannot open '%s': %s\n", out_path,
                strerror(errno));
        return 1;
    }

    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);

    cinfo.image_width = width;
    cinfo.image_height = height;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.restart_in_rows = restart_in_rows;

    cinfo.comp_info[0].h_samp_factor = h0;
    cinfo.comp_info[0].v_samp_factor = v0;
    cinfo.comp_info[1].h_samp_factor = 1;
    cinfo.comp_info[1].v_samp_factor = 1;
    cinfo.comp_info[2].h_samp_factor = 1;
    cinfo.comp_info[2].v_samp_factor = 1;

    jpeg_start_compress(&cinfo, TRUE);

    unsigned char *row = (unsigned char *)malloc((size_t)width * 3u);
    if (row == NULL) {
        fprintf(stderr, "error: out of memory\n");
        jpeg_destroy_compress(&cinfo);
        fclose(fp);
        return 1;
    }

    uint32_t rng = 0x12345678u;
    for (unsigned int y = 0; y < height; y++) {
        double cy = cos((double)y / 131.0);
        int base_b = (int)(((uint64_t)y * 255u) / height);
        for (unsigned int x = 0; x < width; x++) {
            int n = (int)(xorshift32(&rng) % 57u) - 28;
            int r = (int)(128.0 + 100.0 * sin((double)x / 97.0) * cy) + n;
            int g = (int)(((uint64_t)x * 255u) / width) + n;
            int b = base_b + n;
            size_t off = (size_t)x * 3u;
            row[off] = clamp_u8(r);
            row[off + 1] = clamp_u8(g);
            row[off + 2] = clamp_u8(b);
        }
        JSAMPROW row_ptr = row;
        jpeg_write_scanlines(&cinfo, &row_ptr, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    free(row);
    fclose(fp);
    return 0;
}

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* jpeglib.h requires stdio.h and stddef.h to be included first. */
/* clang-format off */
#include <jpeglib.h>
/* clang-format on */

struct jpeg_err_mgr {
    struct jpeg_error_mgr pub;
    jmp_buf jmp;
    int had_error;
    char msg[JMSG_LENGTH_MAX];
};

static void on_jpeg_error_exit(j_common_ptr cinfo)
{
    struct jpeg_err_mgr *err = (struct jpeg_err_mgr *)cinfo->err;
    if (!err->had_error) {
        (*cinfo->err->format_message)(cinfo, err->msg);
        err->had_error = 1;
    }
    longjmp(err->jmp, 1);
}

static void on_jpeg_emit_message(j_common_ptr cinfo, int msg_level)
{
    struct jpeg_err_mgr *err = (struct jpeg_err_mgr *)cinfo->err;
    if (msg_level < 0) {
        if (!err->had_error) {
            (*cinfo->err->format_message)(cinfo, err->msg);
            err->had_error = 1;
        }
        longjmp(err->jmp, 1);
    }
}

static void on_jpeg_output_message(j_common_ptr cinfo)
{
    (void)cinfo;
}

static void init_jpeg_err(struct jpeg_err_mgr *err)
{
    jpeg_std_error(&err->pub);
    err->pub.error_exit = on_jpeg_error_exit;
    err->pub.emit_message = on_jpeg_emit_message;
    err->pub.output_message = on_jpeg_output_message;
    err->had_error = 0;
    err->msg[0] = '\0';
}

struct jpeg_index {
    unsigned int width;
    unsigned int height;
    unsigned int mcu_w;
    unsigned int mcu_h;
    unsigned int mcus_per_row;
    unsigned int mcu_rows;
    unsigned int restart_interval;
    size_t sof_height_offset;
    size_t header_end;
    size_t *row_start;
    size_t *row_end;
};

static void free_jpeg_index(struct jpeg_index *idx)
{
    free(idx->row_start);
    free(idx->row_end);
    idx->row_start = NULL;
    idx->row_end = NULL;
}

static int parse_and_index_jpeg(const unsigned char *buf, size_t len,
                                struct jpeg_index *idx, char *errbuf,
                                size_t errbuf_sz)
{
    memset(idx, 0, sizeof(*idx));

    if (len < 4 || buf[0] != 0xFF || buf[1] != 0xD8) {
        snprintf(errbuf, errbuf_sz, "missing SOI marker (not a JPEG)");
        return -1;
    }

    size_t pos = 2;
    int saw_sof0 = 0;
    int saw_dri = 0;
    int saw_sos = 0;

    while (pos < len) {
        if (buf[pos] != 0xFF) {
            snprintf(errbuf, errbuf_sz,
                     "expected 0xFF marker prefix at offset %zu", pos);
            return -1;
        }
        while (pos < len && buf[pos] == 0xFF) {
            pos++;
        }
        if (pos >= len) {
            snprintf(errbuf, errbuf_sz, "truncated marker in header");
            return -1;
        }
        unsigned char marker = buf[pos++];
        if (marker == 0x00) {
            snprintf(errbuf, errbuf_sz, "unexpected 0xFF00 in header");
            return -1;
        }
        if (marker == 0x01) {
            continue;
        }
        if (marker == 0xD8 || marker == 0xD9 ||
            (marker >= 0xD0 && marker <= 0xD7)) {
            snprintf(errbuf, errbuf_sz,
                     "unexpected standalone marker 0xFF%02X before SOS",
                     marker);
            return -1;
        }

        if (pos + 2 > len) {
            snprintf(errbuf, errbuf_sz,
                     "truncated segment length for marker 0xFF%02X",
                     marker);
            return -1;
        }
        size_t seg_len = ((size_t)buf[pos] << 8) | (size_t)buf[pos + 1];
        if (seg_len < 2 || pos + seg_len > len) {
            snprintf(errbuf, errbuf_sz,
                     "invalid segment length %zu for marker 0xFF%02X",
                     seg_len, marker);
            return -1;
        }

        const unsigned char *payload = buf + pos + 2;
        size_t payload_len = seg_len - 2;

        if (marker == 0xC0) {
            if (saw_sof0) {
                snprintf(errbuf, errbuf_sz, "multiple SOF0 markers");
                return -1;
            }
            if (payload_len < 6) {
                snprintf(errbuf, errbuf_sz, "SOF0 segment too short");
                return -1;
            }
            unsigned int precision = payload[0];
            unsigned int height =
                ((unsigned int)payload[1] << 8) | payload[2];
            unsigned int width =
                ((unsigned int)payload[3] << 8) | payload[4];
            unsigned int nf = payload[5];

            if (precision != 8) {
                snprintf(errbuf, errbuf_sz,
                         "unsupported precision %u (expected 8-bit)",
                         precision);
                return -1;
            }
            if (width == 0 || height == 0) {
                snprintf(errbuf, errbuf_sz,
                         "invalid image dimensions %ux%u", width, height);
                return -1;
            }
            if (nf != 3) {
                snprintf(errbuf, errbuf_sz,
                         "unsupported component count %u (expected 3)",
                         nf);
                return -1;
            }
            if (payload_len != 6 + 3 * nf) {
                snprintf(errbuf, errbuf_sz,
                         "SOF0 length mismatch (%zu vs %u)", payload_len,
                         6 + 3 * nf);
                return -1;
            }

            unsigned int h[3];
            unsigned int v[3];
            for (unsigned int i = 0; i < 3; i++) {
                unsigned char hv = payload[6 + 3 * i + 1];
                h[i] = (hv >> 4) & 0x0Fu;
                v[i] = hv & 0x0Fu;
            }

            int valid_subsampling =
                (h[1] == 1 && v[1] == 1 && h[2] == 1 && v[2] == 1) &&
                ((h[0] == 2 && v[0] == 2) || (h[0] == 2 && v[0] == 1) ||
                 (h[0] == 1 && v[0] == 1));
            if (!valid_subsampling) {
                snprintf(errbuf, errbuf_sz,
                         "unsupported subsampling "
                         "(%ux%u,%ux%u,%ux%u); expected 4:2:0, 4:2:2, "
                         "or 4:4:4",
                         h[0], v[0], h[1], v[1], h[2], v[2]);
                return -1;
            }

            idx->width = width;
            idx->height = height;
            idx->mcu_w = 8u * h[0];
            idx->mcu_h = 8u * v[0];
            idx->mcus_per_row = (width + idx->mcu_w - 1u) / idx->mcu_w;
            idx->mcu_rows = (height + idx->mcu_h - 1u) / idx->mcu_h;
            idx->sof_height_offset = pos + 3;
            saw_sof0 = 1;
        } else if ((marker >= 0xC1 && marker <= 0xC3) ||
                   (marker >= 0xC5 && marker <= 0xC7) ||
                   (marker >= 0xC9 && marker <= 0xCB) ||
                   (marker >= 0xCD && marker <= 0xCF)) {
            snprintf(errbuf, errbuf_sz,
                     "unsupported SOF marker 0xFF%02X (baseline Huffman "
                     "SOF0 required)",
                     marker);
            return -1;
        } else if (marker == 0xDD) {
            if (payload_len != 2) {
                snprintf(errbuf, errbuf_sz, "invalid DRI segment length");
                return -1;
            }
            idx->restart_interval =
                ((unsigned int)payload[0] << 8) | payload[1];
            saw_dri = 1;
        } else if (marker == 0xDA) {
            if (!saw_sof0) {
                snprintf(errbuf, errbuf_sz, "SOS before SOF0");
                return -1;
            }
            if (payload_len < 1) {
                snprintf(errbuf, errbuf_sz, "SOS segment too short");
                return -1;
            }
            unsigned int ns = payload[0];
            if (ns != 3) {
                snprintf(errbuf, errbuf_sz,
                         "unsupported scan component count %u (expected "
                         "3 interleaved)",
                         ns);
                return -1;
            }
            if (payload_len != 1 + 2 * ns + 3) {
                snprintf(errbuf, errbuf_sz, "SOS segment length mismatch");
                return -1;
            }
            unsigned int ss = payload[1 + 2 * ns];
            unsigned int se = payload[2 + 2 * ns];
            unsigned int ahal = payload[3 + 2 * ns];
            if (ss != 0 || se != 63 || ahal != 0) {
                snprintf(errbuf, errbuf_sz,
                         "non-baseline SOS parameters (Ss=%u Se=%u "
                         "AhAl=0x%02X)",
                         ss, se, ahal);
                return -1;
            }
            idx->header_end = pos + seg_len;
            saw_sos = 1;
            pos += seg_len;
            break;
        }

        pos += seg_len;
    }

    if (!saw_sof0 || !saw_sos) {
        snprintf(errbuf, errbuf_sz, "missing SOF0 or SOS marker");
        return -1;
    }
    if (!saw_dri || idx->restart_interval == 0) {
        snprintf(errbuf, errbuf_sz,
                 "missing DRI marker (restart interval of one MCU row "
                 "required)");
        return -1;
    }
    if (idx->restart_interval != idx->mcus_per_row) {
        snprintf(errbuf, errbuf_sz,
                 "DRI restart interval is %u MCUs, expected %u (one MCU "
                 "row)",
                 idx->restart_interval, idx->mcus_per_row);
        return -1;
    }

    idx->row_start =
        (size_t *)malloc((size_t)idx->mcu_rows * sizeof(size_t));
    idx->row_end =
        (size_t *)malloc((size_t)idx->mcu_rows * sizeof(size_t));
    if (idx->row_start == NULL || idx->row_end == NULL) {
        free_jpeg_index(idx);
        snprintf(errbuf, errbuf_sz, "out of memory allocating row index");
        return -1;
    }

    unsigned int row = 0;
    idx->row_start[0] = idx->header_end;
    int saw_eoi = 0;

    while (pos < len) {
        const unsigned char *hit =
            (const unsigned char *)memchr(buf + pos, 0xFF, len - pos);
        if (hit == NULL) {
            break;
        }
        size_t ff_start = (size_t)(hit - buf);
        if (ff_start + 1 >= len) {
            free_jpeg_index(idx);
            snprintf(errbuf, errbuf_sz,
                     "truncated 0xFF byte in entropy data");
            return -1;
        }
        if (buf[ff_start + 1] == 0x00) {
            pos = ff_start + 2;
            continue;
        }

        size_t p = ff_start + 1;
        while (p < len && buf[p] == 0xFF) {
            p++;
        }
        if (p >= len) {
            free_jpeg_index(idx);
            snprintf(errbuf, errbuf_sz,
                     "truncated marker after 0xFF fill bytes");
            return -1;
        }
        unsigned char m = buf[p];
        if (m >= 0xD0 && m <= 0xD7) {
            unsigned int expected_rst = row & 7u;
            if ((unsigned int)(m - 0xD0) != expected_rst) {
                free_jpeg_index(idx);
                snprintf(errbuf, errbuf_sz,
                         "unexpected RST%u after MCU row %u (expected "
                         "RST%u)",
                         (unsigned int)(m - 0xD0), row, expected_rst);
                return -1;
            }
            if (row + 1 >= idx->mcu_rows) {
                free_jpeg_index(idx);
                snprintf(errbuf, errbuf_sz,
                         "too many RST markers (exceeded %u MCU rows)",
                         idx->mcu_rows);
                return -1;
            }
            idx->row_end[row] = ff_start;
            row++;
            idx->row_start[row] = p + 1;
            pos = p + 1;
        } else if (m == 0xD9) {
            idx->row_end[row] = ff_start;
            row++;
            saw_eoi = 1;
            break;
        } else {
            free_jpeg_index(idx);
            snprintf(errbuf, errbuf_sz,
                     "unexpected marker 0xFF%02X in entropy-coded "
                     "segment",
                     m);
            return -1;
        }
    }

    if (!saw_eoi) {
        free_jpeg_index(idx);
        snprintf(errbuf, errbuf_sz, "missing EOI marker");
        return -1;
    }
    if (row != idx->mcu_rows) {
        free_jpeg_index(idx);
        snprintf(errbuf, errbuf_sz,
                 "found %u restart intervals, expected %u MCU rows", row,
                 idx->mcu_rows);
        return -1;
    }

    return 0;
}

struct band_task {
    const unsigned char *jpeg_buf;
    const struct jpeg_index *idx;
    unsigned int own_start;
    unsigned int own_end;
    unsigned char *out_rgb;
    size_t row_stride;
    int status;
    char err_msg[JMSG_LENGTH_MAX];
};

static void *decode_band_worker(void *arg)
{
    struct band_task *task = (struct band_task *)arg;
    const struct jpeg_index *idx = task->idx;
    task->status = 0;
    task->err_msg[0] = '\0';

    unsigned int ext_start =
        (task->own_start > 0) ? (task->own_start - 1u) : 0u;
    unsigned int ext_end = (task->own_end < idx->mcu_rows)
                               ? (task->own_end + 1u)
                               : idx->mcu_rows;

    unsigned int ext_y_start = ext_start * idx->mcu_h;
    unsigned int ext_y_end = ext_end * idx->mcu_h;
    if (ext_y_end > idx->height) {
        ext_y_end = idx->height;
    }
    unsigned int ext_height = ext_y_end - ext_y_start;

    unsigned int own_y_start = task->own_start * idx->mcu_h;
    unsigned int own_y_end = task->own_end * idx->mcu_h;
    if (own_y_end > idx->height) {
        own_y_end = idx->height;
    }
    unsigned int skip_rows = own_y_start - ext_y_start;
    unsigned int keep_rows = own_y_end - own_y_start;

    /* Compute exact size of the band sub-JPEG buffer. */
    size_t sub_size = idx->header_end + 2;
    for (unsigned int r = ext_start; r < ext_end; r++) {
        sub_size += idx->row_end[r] - idx->row_start[r];
        if (r > ext_start) {
            sub_size += 2;
        }
    }

    unsigned char *sub = (unsigned char *)malloc(sub_size);
    if (sub == NULL) {
        task->status = -1;
        snprintf(task->err_msg, sizeof(task->err_msg),
                 "out of memory allocating sub-JPEG (%zu bytes)",
                 sub_size);
        return NULL;
    }

    /* Copy header and patch SOF0 height to the extended band height. */
    memcpy(sub, task->jpeg_buf, idx->header_end);
    sub[idx->sof_height_offset] =
        (unsigned char)((ext_height >> 8) & 0xFFu);
    sub[idx->sof_height_offset + 1] = (unsigned char)(ext_height & 0xFFu);

    /* Copy MCU row slices with RST markers renumbered from RST0. */
    size_t off = idx->header_end;
    for (unsigned int r = ext_start; r < ext_end; r++) {
        unsigned int k = r - ext_start;
        if (k > 0) {
            sub[off++] = 0xFF;
            sub[off++] = (unsigned char)(0xD0u + ((k - 1u) & 7u));
        }
        size_t rlen = idx->row_end[r] - idx->row_start[r];
        memcpy(sub + off, task->jpeg_buf + idx->row_start[r], rlen);
        off += rlen;
    }
    sub[off++] = 0xFF;
    sub[off++] = 0xD9;

    unsigned char *volatile scratch = NULL;
    if (skip_rows > 0) {
        scratch = (unsigned char *)malloc(task->row_stride);
        if (scratch == NULL) {
            free(sub);
            task->status = -1;
            snprintf(task->err_msg, sizeof(task->err_msg),
                     "out of memory allocating overlap scratch row");
            return NULL;
        }
    }

    struct jpeg_decompress_struct cinfo;
    struct jpeg_err_mgr jerr;
    init_jpeg_err(&jerr);
    cinfo.err = &jerr.pub;

    if (setjmp(jerr.jmp)) {
        jpeg_destroy_decompress(&cinfo);
        free(scratch);
        free(sub);
        task->status = -1;
        snprintf(task->err_msg, sizeof(task->err_msg), "%s", jerr.msg);
        return NULL;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, sub, (unsigned long)off);
    jpeg_read_header(&cinfo, TRUE);

    cinfo.out_color_space = JCS_RGB;
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.do_fancy_upsampling = TRUE;

    jpeg_start_decompress(&cinfo);

    if (cinfo.output_width != idx->width ||
        cinfo.output_height != ext_height ||
        cinfo.output_components != 3) {
        snprintf(jerr.msg, sizeof(jerr.msg),
                 "unexpected sub-JPEG output %ux%ux%d (expected %ux%ux3)",
                 cinfo.output_width, cinfo.output_height,
                 cinfo.output_components, idx->width, ext_height);
        jerr.had_error = 1;
        longjmp(jerr.jmp, 1);
    }

    /* Discard top overlap rows while keeping upsampling context warm. */
    while (cinfo.output_scanline < skip_rows) {
        JSAMPROW row_ptr = scratch;
        jpeg_read_scanlines(&cinfo, &row_ptr, 1);
    }

    /* Decode owned scanlines directly into the shared output buffer. */
    unsigned int target_end = skip_rows + keep_rows;
    while (cinfo.output_scanline < target_end) {
        JSAMPROW rows[16];
        unsigned int rem = target_end - cinfo.output_scanline;
        unsigned int batch = (rem < 16u) ? rem : 16u;
        unsigned int base_y =
            own_y_start + (cinfo.output_scanline - skip_rows);
        for (unsigned int i = 0; i < batch; i++) {
            rows[i] =
                task->out_rgb + (size_t)(base_y + i) * task->row_stride;
        }
        jpeg_read_scanlines(&cinfo, rows, batch);
    }

    if (cinfo.output_scanline == cinfo.output_height) {
        jpeg_finish_decompress(&cinfo);
    } else {
        jpeg_abort_decompress(&cinfo);
    }
    jpeg_destroy_decompress(&cinfo);
    free(scratch);
    free(sub);
    return NULL;
}

static int band_decode_rgb(const unsigned char *jpeg_buf, size_t jpeg_len,
                           unsigned char *out_rgb, unsigned int width,
                           unsigned int height, int num_threads,
                           char *errbuf, size_t errbuf_sz)
{
    struct jpeg_index idx;
    if (parse_and_index_jpeg(jpeg_buf, jpeg_len, &idx, errbuf,
                             errbuf_sz) != 0) {
        return -1;
    }

    if (idx.width != width || idx.height != height) {
        free_jpeg_index(&idx);
        snprintf(errbuf, errbuf_sz, "dimension mismatch (%ux%u vs %ux%u)",
                 idx.width, idx.height, width, height);
        return -1;
    }

    unsigned int eff_threads = (unsigned int)num_threads;
    if (eff_threads > idx.mcu_rows) {
        eff_threads = idx.mcu_rows;
    }

    struct band_task *tasks = (struct band_task *)calloc(
        (size_t)eff_threads, sizeof(struct band_task));
    pthread_t *threads = NULL;
    if (eff_threads > 1) {
        threads = (pthread_t *)calloc((size_t)(eff_threads - 1u),
                                      sizeof(pthread_t));
    }
    if (tasks == NULL || (eff_threads > 1 && threads == NULL)) {
        free(tasks);
        free(threads);
        free_jpeg_index(&idx);
        snprintf(errbuf, errbuf_sz,
                 "out of memory allocating thread state");
        return -1;
    }

    size_t row_stride = (size_t)idx.width * 3u;
    for (unsigned int t = 0; t < eff_threads; t++) {
        tasks[t].jpeg_buf = jpeg_buf;
        tasks[t].idx = &idx;
        tasks[t].own_start = (t * idx.mcu_rows) / eff_threads;
        tasks[t].own_end = ((t + 1u) * idx.mcu_rows) / eff_threads;
        tasks[t].out_rgb = out_rgb;
        tasks[t].row_stride = row_stride;
    }

    unsigned int spawned = 0;
    int create_failed = 0;
    for (unsigned int t = 1; t < eff_threads; t++) {
        int rc = pthread_create(&threads[t - 1u], NULL, decode_band_worker,
                                &tasks[t]);
        if (rc != 0) {
            snprintf(errbuf, errbuf_sz, "pthread_create failed: %s",
                     strerror(rc));
            create_failed = 1;
            break;
        }
        spawned++;
    }

    if (!create_failed) {
        decode_band_worker(&tasks[0]);
    }

    for (unsigned int i = 0; i < spawned; i++) {
        pthread_join(threads[i], NULL);
    }

    int ret = create_failed ? -1 : 0;
    if (ret == 0) {
        for (unsigned int t = 0; t < eff_threads; t++) {
            if (tasks[t].status != 0) {
                snprintf(errbuf, errbuf_sz, "band %u: %s", t,
                         tasks[t].err_msg);
                ret = -1;
                break;
            }
        }
    }

    free(threads);
    free(tasks);
    free_jpeg_index(&idx);
    return ret;
}

static int full_decode_rgb(const unsigned char *jpeg_buf, size_t jpeg_len,
                           unsigned char *out_rgb, unsigned int width,
                           unsigned int height, char *errbuf,
                           size_t errbuf_sz)
{
    struct jpeg_decompress_struct cinfo;
    struct jpeg_err_mgr jerr;
    init_jpeg_err(&jerr);
    cinfo.err = &jerr.pub;

    if (setjmp(jerr.jmp)) {
        jpeg_destroy_decompress(&cinfo);
        snprintf(errbuf, errbuf_sz, "%s", jerr.msg);
        return -1;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, (unsigned char *)jpeg_buf,
                 (unsigned long)jpeg_len);
    jpeg_read_header(&cinfo, TRUE);

    cinfo.out_color_space = JCS_RGB;
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.do_fancy_upsampling = TRUE;

    jpeg_start_decompress(&cinfo);
    if (cinfo.output_width != width || cinfo.output_height != height ||
        cinfo.output_components != 3) {
        snprintf(jerr.msg, sizeof(jerr.msg),
                 "reference output %ux%ux%d mismatch (expected %ux%ux3)",
                 cinfo.output_width, cinfo.output_height,
                 cinfo.output_components, width, height);
        jerr.had_error = 1;
        longjmp(jerr.jmp, 1);
    }

    size_t row_stride = (size_t)width * 3u;
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW rows[16];
        unsigned int rem = cinfo.output_height - cinfo.output_scanline;
        unsigned int batch = (rem < 16u) ? rem : 16u;
        unsigned int base_y = cinfo.output_scanline;
        for (unsigned int i = 0; i < batch; i++) {
            rows[i] = out_rgb + (size_t)(base_y + i) * row_stride;
        }
        jpeg_read_scanlines(&cinfo, rows, batch);
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return 0;
}

static unsigned char *read_entire_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "error: cannot open '%s': %s\n", path,
                strerror(errno));
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "error: fseek failed on '%s': %s\n", path,
                strerror(errno));
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz <= 0) {
        fprintf(stderr, "error: empty or unreadable file '%s'\n", path);
        fclose(fp);
        return NULL;
    }
    rewind(fp);

    unsigned char *buf = (unsigned char *)malloc((size_t)sz);
    if (buf == NULL) {
        fprintf(stderr, "error: out of memory reading '%s' (%ld bytes)\n",
                path, sz);
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        fprintf(stderr, "error: short read on '%s'\n", path);
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static int write_ppm(const char *path, const unsigned char *rgb,
                     unsigned int width, unsigned int height)
{
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        fprintf(stderr, "error: cannot open '%s' for writing: %s\n", path,
                strerror(errno));
        return -1;
    }
    if (fprintf(fp, "P6\n%u %u\n255\n", width, height) < 0) {
        fprintf(stderr, "error: failed writing PPM header to '%s'\n",
                path);
        fclose(fp);
        return -1;
    }
    size_t nbytes = (size_t)width * (size_t)height * 3u;
    if (fwrite(rgb, 1, nbytes, fp) != nbytes) {
        fprintf(stderr, "error: failed writing PPM pixels to '%s'\n",
                path);
        fclose(fp);
        return -1;
    }
    if (fclose(fp) != 0) {
        fprintf(stderr, "error: failed closing '%s': %s\n", path,
                strerror(errno));
        return -1;
    }
    return 0;
}

static double now_monotonic_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [--check] [--no-warmup] <in.jpg> <out.ppm> "
            "<threads> [reps]\n",
            prog);
}

int main(int argc, char **argv)
{
    int do_check = 0;
    int do_warmup = 1;
    const char *pos_args[4];
    int npos = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--check") == 0) {
            do_check = 1;
        } else if (strcmp(argv[i], "--no-warmup") == 0) {
            do_warmup = 0;
        } else if (strcmp(argv[i], "-h") == 0 ||
                   strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] == '-' && argv[i][1] != '\0') {
            fprintf(stderr, "error: unknown option '%s'\n", argv[i]);
            usage(argv[0]);
            return 2;
        } else {
            if (npos >= 4) {
                fprintf(stderr, "error: too many arguments\n");
                usage(argv[0]);
                return 2;
            }
            pos_args[npos++] = argv[i];
        }
    }

    if (npos < 3) {
        usage(argv[0]);
        return 2;
    }

    const char *in_path = pos_args[0];
    const char *out_path = pos_args[1];
    int threads = atoi(pos_args[2]);
    int reps = (npos >= 4) ? atoi(pos_args[3]) : 5;

    if (threads < 1) {
        fprintf(stderr, "error: threads must be >= 1\n");
        return 2;
    }
    if (reps < 1) {
        fprintf(stderr, "error: reps must be >= 1\n");
        return 2;
    }

    size_t jpeg_len = 0;
    unsigned char *jpeg_buf = read_entire_file(in_path, &jpeg_len);
    if (jpeg_buf == NULL) {
        return 1;
    }

    /* Validate header up front to learn output dimensions. */
    struct jpeg_index probe;
    char errbuf[256];
    if (parse_and_index_jpeg(jpeg_buf, jpeg_len, &probe, errbuf,
                             sizeof(errbuf)) != 0) {
        fprintf(stderr, "error: %s\n", errbuf);
        free(jpeg_buf);
        return 1;
    }
    unsigned int width = probe.width;
    unsigned int height = probe.height;
    free_jpeg_index(&probe);

    size_t rgb_bytes = (size_t)width * (size_t)height * 3u;
    unsigned char *out_rgb = (unsigned char *)malloc(rgb_bytes);
    double *times = (double *)malloc((size_t)reps * sizeof(double));
    if (out_rgb == NULL || times == NULL) {
        fprintf(stderr, "error: out of memory allocating RGB buffer\n");
        free(out_rgb);
        free(times);
        free(jpeg_buf);
        return 1;
    }

    if (do_warmup) {
        if (band_decode_rgb(jpeg_buf, jpeg_len, out_rgb, width, height,
                            threads, errbuf, sizeof(errbuf)) != 0) {
            fprintf(stderr, "error: %s\n", errbuf);
            free(times);
            free(out_rgb);
            free(jpeg_buf);
            return 1;
        }
    }

    for (int r = 0; r < reps; r++) {
        double t0 = now_monotonic_s();
        if (band_decode_rgb(jpeg_buf, jpeg_len, out_rgb, width, height,
                            threads, errbuf, sizeof(errbuf)) != 0) {
            fprintf(stderr, "error: %s\n", errbuf);
            free(times);
            free(out_rgb);
            free(jpeg_buf);
            return 1;
        }
        double t1 = now_monotonic_s();
        times[r] = t1 - t0;
    }

    qsort(times, (size_t)reps, sizeof(double), cmp_double);
    double min_s = times[0];
    double median_s = (reps % 2 == 1)
                          ? times[reps / 2]
                          : 0.5 * (times[reps / 2 - 1] + times[reps / 2]);
    printf("threads=%d median_s=%.6f min_s=%.6f\n", threads, median_s,
           min_s);

    int exit_code = 0;
    if (do_check) {
        unsigned char *ref_rgb = (unsigned char *)malloc(rgb_bytes);
        if (ref_rgb == NULL) {
            fprintf(stderr,
                    "error: out of memory allocating reference buffer\n");
            exit_code = 1;
        } else if (full_decode_rgb(jpeg_buf, jpeg_len, ref_rgb, width,
                                   height, errbuf, sizeof(errbuf)) != 0) {
            fprintf(stderr, "error: reference decode failed: %s\n",
                    errbuf);
            exit_code = 1;
        } else if (memcmp(out_rgb, ref_rgb, rgb_bytes) == 0) {
            printf("CHECK OK\n");
        } else {
            for (size_t i = 0; i < rgb_bytes; i++) {
                if (out_rgb[i] != ref_rgb[i]) {
                    size_t px = i / 3u;
                    unsigned int y = (unsigned int)(px / width);
                    unsigned int x = (unsigned int)(px % width);
                    unsigned int ch = (unsigned int)(i % 3u);
                    printf(
                        "CHECK FAIL first mismatch at byte %zu "
                        "(y=%u x=%u ch=%u): got=%u expected=%u\n",
                        i, y, x, ch, (unsigned int)out_rgb[i],
                        (unsigned int)ref_rgb[i]);
                    break;
                }
            }
            exit_code = 1;
        }
        free(ref_rgb);
    }

    if (exit_code == 0 && strcmp(out_path, "/dev/null") != 0) {
        if (write_ppm(out_path, out_rgb, width, height) != 0) {
            exit_code = 1;
        }
    }

    free(times);
    free(out_rgb);
    free(jpeg_buf);
    return exit_code;
}

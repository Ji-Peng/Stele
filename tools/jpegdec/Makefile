CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra -Werror
JPEG_CFLAGS ?=
JPEG_LIBS ?= -ljpeg

all: band_decode make_test_jpeg

band_decode: band_decode.c
	$(CC) $(CFLAGS) $(JPEG_CFLAGS) -o $@ $< $(JPEG_LIBS) -lpthread

make_test_jpeg: make_test_jpeg.c
	$(CC) $(CFLAGS) $(JPEG_CFLAGS) -o $@ $< $(JPEG_LIBS) -lm

clean:
	rm -f band_decode make_test_jpeg

.PHONY: all clean

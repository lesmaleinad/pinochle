// Row-major y = xW. All Echo output widths are multiples of 16.
typedef float lane __attribute__((vector_size(16)));

__attribute__((export_name("matvec")))
void matvec(const float *restrict x, const lane *restrict w, lane *restrict y, int rows, int cols) {
    int n = cols/4;
    for (int j = 0; j < n; j++) y[j] = (lane){0};
    for (int i = 0; i < rows; i++, w += n) {
        float a = x[i];
        if (a == 0) continue;
        for (int j = 0; j < n; j += 4) {
            y[j]   += a * w[j];
            y[j+1] += a * w[j+1];
            y[j+2] += a * w[j+2];
            y[j+3] += a * w[j+3];
        }
    }
}

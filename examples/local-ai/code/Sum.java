class Sum {
    static int sum(int[] samples) {
        int total = 0;
        for (int sample : samples) {
            total += sample;
        }
        return total;
    }
}

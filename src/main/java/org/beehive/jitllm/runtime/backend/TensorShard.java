package org.beehive.jitllm.runtime.backend;

// @formatter:off
/**
 * One device's share of every layer in a tensor split ({@code --split-mode tensor}): which heads,
 * which columns of a feed-forward layer and which experts it holds.
 *
 * <p>Everything is split evenly, and a split that does not divide evenly is refused when the shard
 * is asked for it rather than rounded: devices holding different widths would need different
 * graphs, and a remainder on one device would leave the others waiting on it at every all-reduce.
 * Quantized weights are cut on whole blocks, so a width cut across the input of a projection must
 * leave each device a multiple of the block size.
 *
 * @param rank this device's position among the devices, from 0
 * @param ranks how many devices share each layer
 */
// @formatter:on
public record TensorShard(int rank, int ranks) {

    public TensorShard {
        if (ranks < 1) {
            throw new IllegalArgumentException("a tensor split needs at least one device");
        }
        if (rank < 0 || rank >= ranks) {
            throw new IllegalArgumentException("rank " + rank + " is not one of " + ranks);
        }
    }

    /** A range {@code [start, end)} of something counted: heads, rows, columns or experts. */
    public record Range(int start, int end) {
        public int count() {
            return end - start;
        }
    }

    /**
     * This device's {@code total / ranks} of {@code total} things named {@code what}, in groups of
     * {@code granularity}: the heads of an attention layer (granularity 1), or the columns of a
     * quantized projection's input (granularity the block size).
     */
    public Range of(String what, int total, int granularity) {
        if (granularity < 1) {
            throw new IllegalArgumentException("granularity must be at least 1");
        }
        if (total % ((long) ranks * granularity) != 0) {
            throw new IllegalArgumentException(
                    "--split-mode tensor cannot share "
                            + total
                            + " "
                            + what
                            + " evenly between "
                            + ranks
                            + " devices"
                            + (granularity > 1 ? " in blocks of " + granularity : ""));
        }
        int each = total / ranks;
        return new Range(rank * each, (rank + 1) * each);
    }

    /** This device's heads of {@code heads}. */
    public Range heads(String what, int heads) {
        return of(what, heads, 1);
    }

    /** This device's experts of {@code experts}. */
    public Range experts(int experts) {
        return of("experts", experts, 1);
    }

    /** Whether this is the device that also computes what is not split, such as the logits. */
    public boolean leads() {
        return rank == 0;
    }
}

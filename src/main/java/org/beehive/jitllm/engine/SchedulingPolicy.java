/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package org.beehive.jitllm.engine;

/**
 * Which request the scheduler admits next and which one it preempts, after vLLM's {@code
 * --scheduling-policy}.
 *
 * <p>Both policies admit from the head of the queue only and keep head-of-line blocking; what
 * differs is how the queue is ordered and how a victim is chosen.
 */
public enum SchedulingPolicy {

    /**
     * First come, first served: the queue is arrival order, a preempted request goes back to its
     * front, and the victim is the request admitted last. A request's {@code priority} is ignored,
     * as it is under vLLM's {@code fcfs}. The default.
     */
    FCFS,

    /**
     * The queue is ordered by {@code (priority, arrival)}: a lower priority value runs sooner, and
     * equal priorities run in arrival order. A preempted request is requeued by the same key. The
     * victim is the running request with the worst key, the highest priority value and then the
     * latest arrival. A waiting request whose priority is strictly better than a running one's may
     * preempt it to be admitted when the slots or the pool are full.
     */
    PRIORITY;

    /** Parses {@code fcfs} or {@code priority}, case-insensitively, as the CLI flag spells them. */
    public static SchedulingPolicy parse(String value) {
        if (value != null) {
            for (SchedulingPolicy policy : values()) {
                if (policy.name().equalsIgnoreCase(value.trim())) {
                    return policy;
                }
            }
        }
        throw new IllegalArgumentException(
                "unknown scheduling policy '" + value + "'; expected fcfs or priority");
    }
}

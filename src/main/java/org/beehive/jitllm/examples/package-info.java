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
/**
 * Runnable examples of the public API.
 *
 * <p>Each class here is a {@code main} that does one thing and prints what it did. They are the
 * worked answer to "how do I use this from my own code": they import only {@code api} types, they
 * never touch a backend, a task graph or a GGUF type, and they are the same shape an embedder's
 * code should be.
 *
 * <p>Run one the way the launcher does, with a TornadoVM argument file (the jar carries jitllm's
 * classes only): the one {@code ./mvnw package} stages for a backend from Maven Central, or an
 * SDK's {@code $TORNADOVM_HOME/tornado-argfile} after a {@code -Dtornadovm.sdk} build, passing a
 * model file:
 *
 * <pre>
 *   java @target/tornadovm/metal.argfile --add-modules jdk.incubator.vector \
 *        -cp target/jitllm-&lt;version&gt;.jar \
 *        org.beehive.jitllm.examples.HelloGeneration model.gguf
 * </pre>
 *
 * <p>To run on an accelerator, launch through {@code jitllm}, which sets the JVM flags and {@code
 * -Duse.tornadovm=true} that {@link org.beehive.jitllm.api.ModelOptions} reads.
 */
package org.beehive.jitllm.examples;

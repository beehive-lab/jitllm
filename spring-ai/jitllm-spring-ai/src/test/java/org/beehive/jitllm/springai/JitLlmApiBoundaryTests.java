/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.beehive.jitllm.springai;

import static com.tngtech.archunit.base.DescribedPredicate.not;
import static com.tngtech.archunit.core.domain.JavaClass.Predicates.belongToAnyOf;
import static com.tngtech.archunit.core.domain.JavaClass.Predicates.resideInAPackage;
import static com.tngtech.archunit.core.domain.JavaClass.Predicates.resideInAnyPackage;
import static com.tngtech.archunit.lang.syntax.ArchRuleDefinition.noClasses;

import com.tngtech.archunit.core.domain.JavaClasses;
import com.tngtech.archunit.core.importer.ClassFileImporter;
import com.tngtech.archunit.core.importer.ImportOption;
import org.beehive.jitllm.runtime.backend.BackendId;
import org.beehive.jitllm.runtime.memory.MemoryPlan;
import org.junit.jupiter.api.Test;

/**
 * The integration uses jitLLM only through its public facade, {@code org.beehive.jitllm.api}, like
 * the LangChain4j and Quarkus integrations, plus the two runtime types the facade's own signatures
 * expose: {@link BackendId} ({@code ModelOptions.Builder.backend}) and {@link MemoryPlan} ({@code
 * LocalModels.preflight}, {@code InsufficientDeviceMemoryException.plan}).
 *
 * @author Michalis Papadimitriou
 */
class JitLlmApiBoundaryTests {

    @Test
    void usesOnlyThePublicJitLlmApi() {
        JavaClasses classes =
                new ClassFileImporter()
                        .withImportOption(ImportOption.Predefined.DO_NOT_INCLUDE_TESTS)
                        .importPackages("org.beehive.jitllm.springai");
        noClasses()
                .that()
                .resideInAPackage("org.beehive.jitllm.springai..")
                .should()
                .dependOnClassesThat(
                        resideInAPackage("org.beehive.jitllm..")
                                .and(
                                        not(
                                                resideInAnyPackage(
                                                        "org.beehive.jitllm.springai..",
                                                        "org.beehive.jitllm.api..")))
                                .and(not(belongToAnyOf(BackendId.class, MemoryPlan.class))))
                .check(classes);
    }
}

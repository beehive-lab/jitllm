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
package org.beehive.jitllm.inference.grammar;

import java.math.BigDecimal;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * An independent validator for the schema subset the compiler supports, to check generated output
 * against the schema rather than against the grammar built from it.
 */
final class SchemaValidator {

    private final Object root;

    private SchemaValidator(Object root) {
        this.root = root;
    }

    /** Null if {@code value} satisfies {@code schema}; otherwise why not. */
    static String check(String schema, Object value) {
        Object doc = Json.parse(schema);
        return new SchemaValidator(doc).check(doc, value, "$");
    }

    @SuppressWarnings("unchecked")
    private String check(Object schemaNode, Object v, String at) {
        if (Boolean.TRUE.equals(schemaNode)) {
            return null;
        }
        Map<String, Object> s = (Map<String, Object>) schemaNode;
        if (Boolean.TRUE.equals(s.get("nullable")) && v == Json.NULL) {
            return null;
        }
        if (s.containsKey("$ref")) {
            return check(resolve((String) s.get("$ref")), v, at);
        }
        if (s.containsKey("const")) {
            return Json.write(s.get("const")).equals(Json.write(v)) ? null : at + ": not const";
        }
        if (s.containsKey("enum")) {
            for (Object e : (List<Object>) s.get("enum")) {
                if (Json.write(e).equals(Json.write(v))) {
                    return null;
                }
            }
            return at + ": not in enum";
        }
        for (String key : List.of("anyOf", "oneOf")) {
            if (s.containsKey(key)) {
                for (Object branch : (List<Object>) s.get(key)) {
                    if (check(branch, v, at) == null) {
                        return null;
                    }
                }
                return at + ": matches no " + key + " branch";
            }
        }
        Object type = s.get("type");
        if (type instanceof List<?> types) {
            for (Object t : types) {
                if (checkType((String) t, s, v, at) == null) {
                    return null;
                }
            }
            return at + ": matches none of " + types;
        }
        if (type instanceof String t) {
            return checkType(t, s, v, at);
        }
        if (s.containsKey("properties")) {
            return checkType("object", s, v, at);
        }
        if (s.containsKey("items")) {
            return checkType("array", s, v, at);
        }
        return null;
    }

    @SuppressWarnings("unchecked")
    private String checkType(String type, Map<String, Object> s, Object v, String at) {
        switch (type) {
            case "null":
                return v == Json.NULL ? null : at + ": not null";
            case "boolean":
                return v instanceof Boolean ? null : at + ": not boolean";
            case "string":
                {
                    if (!(v instanceof String str)) {
                        return at + ": not string";
                    }
                    int length = str.codePointCount(0, str.length());
                    if (s.get("minLength") instanceof Json.Num n && length < n.value().intValue()) {
                        return at + ": too short";
                    }
                    if (s.get("maxLength") instanceof Json.Num n && length > n.value().intValue()) {
                        return at + ": too long";
                    }
                    if (s.get("pattern") instanceof String p
                            && !Pattern.compile(p).matcher(str).find()) {
                        return at + ": does not match " + p;
                    }
                    return null;
                }
            case "integer":
            case "number":
                {
                    if (!(v instanceof Json.Num n)) {
                        return at + ": not a number";
                    }
                    if (type.equals("integer") && n.text().matches(".*[.eE].*")) {
                        return at + ": not an integer literal";
                    }
                    boolean bounded =
                            s.containsKey("minimum")
                                    || s.containsKey("maximum")
                                    || s.containsKey("exclusiveMinimum")
                                    || s.containsKey("exclusiveMaximum");
                    if (!bounded) {
                        return null; // the literal's shape is all there is to check
                    }
                    BigDecimal x = n.value();
                    if (s.get("minimum") instanceof Json.Num m && x.compareTo(m.value()) < 0) {
                        return at + ": below minimum";
                    }
                    if (s.get("maximum") instanceof Json.Num m && x.compareTo(m.value()) > 0) {
                        return at + ": above maximum";
                    }
                    if (s.get("exclusiveMinimum") instanceof Json.Num m
                            && x.compareTo(m.value()) <= 0) {
                        return at + ": not above exclusiveMinimum";
                    }
                    if (s.get("exclusiveMaximum") instanceof Json.Num m
                            && x.compareTo(m.value()) >= 0) {
                        return at + ": not below exclusiveMaximum";
                    }
                    return null;
                }
            case "object":
                {
                    if (!(v instanceof Map<?, ?> obj)) {
                        return at + ": not object";
                    }
                    Map<String, Object> props =
                            (Map<String, Object>) s.getOrDefault("properties", Map.of());
                    for (Object r : (List<Object>) s.getOrDefault("required", List.of())) {
                        if (!obj.containsKey(r)) {
                            return at + ": missing " + r;
                        }
                    }
                    Object additional = s.get("additionalProperties");
                    for (Map.Entry<?, ?> e : obj.entrySet()) {
                        String key = (String) e.getKey();
                        String err;
                        if (props.containsKey(key)) {
                            err = check(props.get(key), e.getValue(), at + "." + key);
                        } else if (Boolean.FALSE.equals(additional)
                                || (additional == null && !props.isEmpty())) {
                            err = at + ": unexpected property " + key;
                        } else {
                            err =
                                    check(
                                            additional == null ? Boolean.TRUE : additional,
                                            e.getValue(),
                                            at + "." + key);
                        }
                        if (err != null) {
                            return err;
                        }
                    }
                    return null;
                }
            case "array":
                {
                    if (!(v instanceof List<?> list)) {
                        return at + ": not array";
                    }
                    if (s.get("minItems") instanceof Json.Num n
                            && list.size() < n.value().intValue()) {
                        return at + ": too few items";
                    }
                    if (s.get("maxItems") instanceof Json.Num n
                            && list.size() > n.value().intValue()) {
                        return at + ": too many items";
                    }
                    List<Object> prefix = (List<Object>) s.getOrDefault("prefixItems", List.of());
                    Object items = s.getOrDefault("items", Boolean.TRUE);
                    for (int i = 0; i < list.size(); i++) {
                        Object itemSchema = i < prefix.size() ? prefix.get(i) : items;
                        if (Boolean.FALSE.equals(itemSchema)) {
                            return at + ": too many items for the tuple";
                        }
                        String err = check(itemSchema, list.get(i), at + "[" + i + "]");
                        if (err != null) {
                            return err;
                        }
                    }
                    return null;
                }
            default:
                return at + ": unknown type " + type;
        }
    }

    @SuppressWarnings("unchecked")
    private Object resolve(String pointer) {
        Object node = root;
        String fragment = pointer.substring(1);
        if (fragment.isEmpty()) {
            return node;
        }
        for (String token : fragment.substring(1).split("/")) {
            node = ((Map<String, Object>) node).get(token.replace("~1", "/").replace("~0", "~"));
        }
        return node;
    }
}

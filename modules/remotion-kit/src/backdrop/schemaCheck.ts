/**
 * The JSON Schema subset of `schema/validate.mjs`, for the browser bundle (that file reads the schema from disk and is
 * Node only): type (one name or a list, null included), required, properties, additionalProperties, items, minItems,
 * maxItems, enum, pattern, minLength, minimum, maximum, exclusiveMinimum, local $ref. `test/backdrop.test.ts` runs both
 * validators on the same cases.
 */
type Schema = { readonly [k: string]: unknown };

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

function typeOk(type: unknown, v: unknown): boolean {
  if (Array.isArray(type)) return type.some((t) => typeOk(t, v));
  switch (type) {
    case 'null': return v === null;
    case 'object': return isObj(v);
    case 'array': return Array.isArray(v);
    case 'string': return typeof v === 'string';
    case 'number': return typeof v === 'number' && Number.isFinite(v);
    case 'integer': return Number.isInteger(v);
    case 'boolean': return typeof v === 'boolean';
    default: return true;
  }
}

function resolve(root: Schema, schema: Schema): Schema {
  const ref = schema.$ref;
  if (typeof ref !== 'string') return schema;
  if (!ref.startsWith('#/')) throw new Error(`unsupported $ref ${ref}`);
  let node: unknown = root;
  for (const part of ref.slice(2).split('/')) node = (node as Record<string, unknown>)[part];
  return node as Schema;
}

function walk(root: Schema, schemaIn: Schema, value: unknown, path: string, errors: string[]): void {
  const s = resolve(root, schemaIn);
  if (s.type && !typeOk(s.type, value)) {
    errors.push(`${path || '/'}: expected ${([] as unknown[]).concat(s.type).join(' or ')}`);
    return;
  }
  const en = s.enum as readonly unknown[] | undefined;
  if (en && !en.includes(value)) errors.push(`${path || '/'}: must be one of ${en.join(', ')}`);
  if (typeof value === 'string') {
    if (typeof s.minLength === 'number' && value.length < s.minLength) errors.push(`${path}: must not be empty`);
    if (typeof s.pattern === 'string' && !new RegExp(s.pattern).test(value)) errors.push(`${path}: does not match ${s.pattern}`);
  }
  if (typeof value === 'number') {
    if (typeof s.minimum === 'number' && value < s.minimum) errors.push(`${path}: must be >= ${s.minimum}`);
    if (typeof s.maximum === 'number' && value > s.maximum) errors.push(`${path}: must be <= ${s.maximum}`);
    if (typeof s.exclusiveMinimum === 'number' && value <= s.exclusiveMinimum) errors.push(`${path}: must be > ${s.exclusiveMinimum}`);
  }
  if (Array.isArray(value)) {
    if (typeof s.minItems === 'number' && value.length < s.minItems) errors.push(`${path}: needs at least ${s.minItems} items`);
    if (typeof s.maxItems === 'number' && value.length > s.maxItems) errors.push(`${path}: allows at most ${s.maxItems} items`);
    if (isObj(s.items)) value.forEach((v, i) => walk(root, s.items as Schema, v, `${path}/${i}`, errors));
  }
  if (isObj(value)) {
    for (const key of (s.required as readonly string[] | undefined) ?? []) if (!Object.hasOwn(value, key)) errors.push(`${path}/${key}: required`);
    const props = (s.properties as Record<string, Schema> | undefined) ?? {};
    for (const [key, v] of Object.entries(value)) {
      if (Object.hasOwn(props, key)) walk(root, props[key], v, `${path}/${key}`, errors);
      else if (s.additionalProperties === false) errors.push(`${path}/${key}: unknown key`);
      else if (isObj(s.additionalProperties)) walk(root, s.additionalProperties as Schema, v, `${path}/${key}`, errors);
    }
  }
}

/** Errors of `value` against `schema` (empty when valid). */
export function schemaErrors(schema: Schema, value: unknown): string[] {
  const errors: string[] = [];
  walk(schema, schema, value, '', errors);
  return errors;
}

// Dependency-free validator for notebook-theme.schema.json. It implements the JSON Schema subset the
// schema uses: type, required, properties, additionalProperties (boolean or schema), items, minItems,
// maxItems, enum, pattern, minLength, minimum, maximum, exclusiveMinimum, local $ref (#/definitions/..).
// Runs under plain `node --test`; the schema is read from disk.
import fs from 'node:fs';

const schemaUrl = new URL('./notebook-theme.schema.json', import.meta.url);
let cached;
export function loadSchema() {
  cached ??= JSON.parse(fs.readFileSync(schemaUrl, 'utf8'));
  return cached;
}

const isObj = (v) => typeof v === 'object' && v !== null && !Array.isArray(v);

function typeOk(type, v) {
  switch (type) {
    case 'object': return isObj(v);
    case 'array': return Array.isArray(v);
    case 'string': return typeof v === 'string';
    case 'number': return typeof v === 'number' && Number.isFinite(v);
    case 'integer': return Number.isInteger(v);
    case 'boolean': return typeof v === 'boolean';
    default: return true;
  }
}

function resolve(root, schema) {
  if (!schema.$ref) return schema;
  if (!schema.$ref.startsWith('#/')) throw new Error(`unsupported $ref ${schema.$ref}`);
  let node = root;
  for (const part of schema.$ref.slice(2).split('/')) node = node[part];
  return node;
}

function walk(root, schemaIn, value, path, errors) {
  const schema = resolve(root, schemaIn);
  if (schema.type && !typeOk(schema.type, value)) {
    errors.push(`${path || '/'}: expected ${schema.type}`);
    return;
  }
  if (schema.enum && !schema.enum.includes(value)) errors.push(`${path || '/'}: must be one of ${schema.enum.join(', ')}`);
  if (typeof value === 'string') {
    if (schema.minLength !== undefined && value.length < schema.minLength) errors.push(`${path}: must not be empty`);
    if (schema.pattern && !new RegExp(schema.pattern).test(value)) errors.push(`${path}: does not match ${schema.pattern}`);
  }
  if (typeof value === 'number') {
    if (schema.minimum !== undefined && value < schema.minimum) errors.push(`${path}: must be >= ${schema.minimum}`);
    if (schema.maximum !== undefined && value > schema.maximum) errors.push(`${path}: must be <= ${schema.maximum}`);
    if (schema.exclusiveMinimum !== undefined && value <= schema.exclusiveMinimum) errors.push(`${path}: must be > ${schema.exclusiveMinimum}`);
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) errors.push(`${path}: needs at least ${schema.minItems} items`);
    if (schema.maxItems !== undefined && value.length > schema.maxItems) errors.push(`${path}: allows at most ${schema.maxItems} items`);
    if (schema.items) value.forEach((v, i) => walk(root, schema.items, v, `${path}/${i}`, errors));
  }
  if (isObj(value)) {
    for (const key of schema.required ?? []) if (!Object.hasOwn(value, key)) errors.push(`${path}/${key}: required`);
    const props = schema.properties ?? {};
    for (const [key, v] of Object.entries(value)) {
      if (Object.hasOwn(props, key)) walk(root, props[key], v, `${path}/${key}`, errors);
      else if (schema.additionalProperties === false) errors.push(`${path}/${key}: unknown key (put scene specific values in extras)`);
      else if (isObj(schema.additionalProperties)) walk(root, schema.additionalProperties, v, `${path}/${key}`, errors);
    }
  }
}

/** @returns {{ok: boolean, errors: string[]}} */
export function validateNotebookTheme(theme) {
  const schema = loadSchema();
  const errors = [];
  walk(schema, schema, theme, '', errors);
  return { ok: errors.length === 0, errors };
}

export function assertNotebookTheme(theme, label = 'theme') {
  const { ok, errors } = validateNotebookTheme(theme);
  if (!ok) throw new Error(`${label} is not a valid notebook theme:\n${errors.join('\n')}`);
  return theme;
}

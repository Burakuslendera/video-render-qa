export function loadSchema(): Record<string, unknown>;
export function validateNotebookTheme(theme: unknown): { ok: boolean; errors: string[] };
export function assertNotebookTheme<T>(theme: T, label?: string): T;
export function loadShaderBackdropSchema(): Record<string, unknown>;
export function validateShaderBackdropRecipe(recipe: unknown): { ok: boolean; errors: string[] };
export function assertShaderBackdropRecipe<T>(recipe: T, label?: string): T;

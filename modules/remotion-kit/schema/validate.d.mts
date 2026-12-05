export function loadSchema(): Record<string, unknown>;
export function validateNotebookTheme(theme: unknown): { ok: boolean; errors: string[] };
export function assertNotebookTheme<T>(theme: T, label?: string): T;

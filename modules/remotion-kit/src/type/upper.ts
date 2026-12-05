/**
 * Locale-aware case mapping (T30). CSS case transforms ignore the locale rules the document does not declare, e.g. the
 * Turkish dotted capital I; map the string in code instead and put the result in the DOM.
 */
export const upper = (text: string, locale?: string): string => text.toLocaleUpperCase(locale);
export const lower = (text: string, locale?: string): string => text.toLocaleLowerCase(locale);

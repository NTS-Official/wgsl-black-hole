import { zhCN, type MessageKey } from './zh-CN';

/**
 * Locale plumbing.
 *
 * The interface never writes display text itself: it renders the markup in
 * `index.html`, applies `data-i18n` / `data-i18n-aria` keys from the active
 * catalogue, and builds control rows from a definition table whose labels are
 * keys. Adding a locale means adding a catalogue here and selecting it; neither
 * the markup nor the component code has to change.
 */
export type Catalogue = Record<MessageKey, string>;

export const catalogues: Record<string, Catalogue> = {
  'zh-CN': zhCN,
};

/** The language the document is rendered in. */
export const LOCALE = 'zh-CN';

type Values = Record<string, string | number>;

const numberFormatters = new Map<string, Intl.NumberFormat>();

export function t(key: MessageKey, values?: Values): string {
  const template = catalogues[LOCALE][key] ?? key;
  if (!values) return template;
  return template.replace(/\{(\w+)\}/g, (match, name: string) =>
    name in values ? String(values[name]) : match);
}

/** Locale-aware fixed-precision number, used by every readout and slider value. */
export function formatNumber(value: number, digits: number): string {
  if (!Number.isFinite(value)) return t('readout.empty');
  const key = `${LOCALE}:${digits}`;
  let formatter = numberFormatters.get(key);
  if (!formatter) {
    formatter = new Intl.NumberFormat(LOCALE, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
    numberFormatters.set(key, formatter);
  }
  return formatter.format(value);
}

/** Fill every annotated node under `root` from the active catalogue. */
export function applyTranslations(root: ParentNode): void {
  for (const element of root.querySelectorAll<HTMLElement>('[data-i18n]')) {
    element.textContent = t(element.dataset.i18n as MessageKey);
  }
  for (const element of root.querySelectorAll<HTMLElement>('[data-i18n-aria]')) {
    element.setAttribute('aria-label', t(element.dataset.i18nAria as MessageKey));
  }
}

/** Set the document's title and description from the catalogue. */
export function applyDocumentTranslations(): void {
  document.title = t('app.title');
  document.documentElement.lang = LOCALE;
  const description = document.querySelector<HTMLMetaElement>('meta[name="description"]');
  if (description) description.content = t('app.description');
}

export type { MessageKey };

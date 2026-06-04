/**
 * logger
 *
 * Lightweight dev-mode logger that can be silenced in production.
 * All AI pipeline output goes through here so logs can be
 * filtered by tag without touching console.log directly.
 */

const IS_DEV = __DEV__;

type LogLevel = 'info' | 'warn' | 'error' | 'debug';

function log(level: LogLevel, tag: string, message: string, data?: unknown) {
  if (!IS_DEV && level === 'debug') return;
  const prefix = `[${tag}]`;
  switch (level) {
    case 'error':
      console.error(prefix, message, data ?? '');
      break;
    case 'warn':
      console.warn(prefix, message, data ?? '');
      break;
    default:
      console.log(prefix, message, data ?? '');
  }
}

export const logger = {
  info:  (tag: string, msg: string, data?: unknown) => log('info',  tag, msg, data),
  warn:  (tag: string, msg: string, data?: unknown) => log('warn',  tag, msg, data),
  error: (tag: string, msg: string, data?: unknown) => log('error', tag, msg, data),
  debug: (tag: string, msg: string, data?: unknown) => log('debug', tag, msg, data),
};

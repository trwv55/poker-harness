import { isUnavailableHandError, type ReplayApiError } from '@/shared/api';

export interface ErrorCopy {
  title: string;
  text: string;
  /** Имеет ли смысл кнопка «повторить». */
  retryable: boolean;
}

/**
 * Тексты ошибок. Коды `no_enriched`/`no_canonical` — не сбой: рука сохранена, но
 * до движка не дошла, и «повторить» здесь честно бессмысленно (§4.3).
 */
export function errorCopy(error: ReplayApiError): ErrorCopy {
  switch (error.code) {
    case 'not_found':
      return {
        title: 'рука не найдена',
        text: 'Проверьте номер руки: такой записи нет или она удалена.',
        retryable: true,
      };
    case 'not_dev':
      return {
        title: 'нет доступа',
        text: 'Вход в v1 открыт только роли dev. Токенов и ссылок из бота пока нет.',
        retryable: false,
      };
    case 'no_enriched':
      return {
        title: 'реплеера нет: кадры не собраны',
        text: 'Рука сохранена, но enriched-чекпоинт не пройден. Показывать нечего — это не сбой загрузки.',
        retryable: false,
      };
    case 'no_canonical':
      return {
        title: 'реплеера нет: рука не дошла до движка',
        text: 'Каноническая рука не собрана, поэтому кадров нет. Это состояние данных, а не сети.',
        retryable: false,
      };
    case 'network':
      return {
        title: 'нет связи с API',
        text: 'Сервер не ответил. Проверьте, что он запущен, и повторите.',
        retryable: true,
      };
    case 'contract':
      return {
        title: 'ответ API не соответствует контракту',
        text: 'Поля ответа не совпали со схемой. Это расхождение контракта, а не ваша ошибка.',
        retryable: true,
      };
    case 'bad_request':
      return {
        title: 'некорректный запрос',
        text: error.message,
        retryable: false,
      };
    default:
      return {
        title: isUnavailableHandError(error) ? 'реплеера нет' : 'не удалось загрузить руку',
        text: error.message,
        retryable: true,
      };
  }
}

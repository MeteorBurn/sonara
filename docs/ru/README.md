# SONARA — документация на русском языке

SONARA — библиотека анализа музыки на Rust с Python-интерфейсом. Она извлекает
численные характеристики аудио: темп, атаки, спектральный состав, тембр,
гармонию, громкость и структуру. Поверх этих измерений работают перцептивные
эвристики. Это разные уровни достоверности:
например, спектральный центроид измеряет распределение частот, а `valence`
лишь приближённо описывает эмоциональную окраску.

Справочник описывает исходники **SONARA 0.3.8.dev1** (схема результата 8).
Его основа подготовлена по ревизии `0c2a4b3` от 23 сентября 2026 года и
дополняется вместе с кодом. Он охватывает собственные модули Rust-ядра, Python-привязок
и Python-пакета. Внешние зависимости описаны по их роли, без попытки заменить
их документацию. Это справочник реализации и основных семейств API,
а не обещание полной совместимости с librosa или переведённый rustdoc каждого
вспомогательного символа.

## Как читать

| Раздел | Что в нём искать |
|---|---|
| [API и конвейер](api.md) | Установка, примеры Rust/Python, режимы и полный реестр групп, формы данных, ошибки, JSON, кеш и augment |
| [Численное ядро и DSP](dsp.md) | Загрузка/ресэмплинг, FFT/STFT/CQT, фильтры, MFCC/chroma, pitch, разделение, эффекты и последовательности |
| [Ритм, темп и гармония](rhythm-tonality.md) | Onset, ACF/DP, beat grid, tempogram, размер, HPCP, аккорды, тональность, диссонанс |
| [Признаки, структура и сходство](descriptors-models.md) | LUFS/true peak, энергия и настроение, структура, similarity/fingerprint, вокальность и компоненты aggression |

Если задача — проанализировать музыкальную библиотеку, начните с API.
Если нужно понять, почему изменился BPM или что именно означает оценка,
перейдите к соответствующему алгоритму. В каждой главе есть ссылки на код,
параметры и ограничения: название известного метода не означает, что здесь
реализованы все варианты этого метода из научной литературы.

## Два вида пресетов

Анализ задают две независимые настройки. Любое значение одной сочетается с любым
значением другой.

| Настройка | Что выбирает | Значения | По умолчанию |
|---|---|---|---|
| `mode` | какие признаки считать | `compact`, `playlist`, `full` | `compact` |
| `grid_mode` | каким алгоритмом искать темп и доли | `sonara`, `normal`, `dynamic`, `high_precision`, `high_precision_dynamic`, `high_precision_auto` | `sonara` |

```python
r = sonara.analyze_file("track.flac", mode="playlist", grid_mode="high_precision")
```

`grid_mode` не добавляет признаков. Он меняет значения тех, что стоят на долях:
BPM, доли, начала тактов, размер, кривая темпа, части, аккорды по долям,
танцевальность, настроение, вектор сходства. Громкость, спектр, тембр,
тональность и отпечаток от него не зависят. Результаты с разными пресетами сетки
между собой не сравнивать: на одну библиотеку — один пресет. Обе настройки
записываются в `provenance`.

- Клубная музыка с ровным темпом — `high_precision`.
- Поп-музыка или размер 3/4 — `sonara`.
- Меняющийся темп — `dynamic` или `high_precision_dynamic`.
- Коммерческое использование — любой, кроме трёх `high_precision`: веса их сети это
  запрещают.

Набор признаков каждого режима: [Режимы](api.md#режимы-и-явный-выбор-признаков).
Алгоритмы сетки: [Пресет сетки](api.md#пресет-сетки-grid_mode) и
[их устройство](rhythm-tonality.md#пресеты-сетки-rekordboxrs).

## Архитектура и путь сигнала

```text
Файл ── декодирование ───────────────────┐
                                      ├─ analyze_channels + AnalysisConfig
Массив f32 (моно или каналы) + его sr ──┘
    │
    ├─ по каналам на их частоте: громкость BS.1770 / R128, пик, крест-фактор,
    │  огибающая, стерео; сетка, если `grid_mode` не `sonara`
    ├─ сведение в моно → ресэмплинг до частоты анализа
    ├─ кадровый проход: Hann → FFT → модуль / мощность
    │     ├─ mel → log-mel → MFCC и атаки → темп / удары
    │     ├─ chroma → тональность
    │     ├─ спектральные пики → HPCP / аккорды / диссонанс
    │     └─ центроид / bandwidth / rolloff / flatness / contrast
    ├─ временные измерения: RMS, ZCR
    ├─ опциональные траектории, структура, fingerprint
    └─ TrackAnalysis + provenance
          ├─ типизированный результат Rust
          └─ PyO3 → словарь Python → TrackAnalysis(dict)
```

Объединённый анализ переиспользует FFT, а не вызывает независимо все
standalone-функции. Отдельные DSP-модули нужны для собственных цепочек обработки.
Граф вычислительных зависимостей шире выдаваемого результата: `mood` считает
диссонанс, а `aggression` — danceability и диссонанс, не публикуя их наружу без
запроса. Подробнее — [конвейер](api.md).

Rust-ядро не зависит от PyO3. Крейтом `sonara-python` реализовано преобразование
массивов, конфигурации, ошибок и результатов, но не второе DSP-ядро. Python-фасад
добавляет удобный словарь результата, сравнение и отображение.

## Карта всех модулей Rust-ядра

Пути ниже относятся к собственным исходникам библиотеки. Файлы `mod.rs`
объединяют подмодули; это не отдельные алгоритмы.

| Модуль / исходник | Назначение | Описание |
|---|---|---|
| [lib.rs](../../sonara/src/lib.rs) | Объявление модулей, feature gates и корневые экспорты типов/ошибок | [API](api.md) |
| [types.rs](../../sonara/src/types.rs) | `Float = f32`, массивы аудио и спектра, параметры окон/нормализации | [DSP](dsp.md) |
| [error.rs](../../sonara/src/error.rs) | `SonaraError`, тип `Result`, разделение входных, файловых и численных ошибок | [API](api.md) |
| [analyze.rs](../../sonara/src/analyze.rs) | Описание модуля анализа и его публичные имена | [API](api.md) |
| [analyze/registry.rs](../../sonara/src/analyze/registry.rs) | Реестр признаков, режимы, зависимости признаков | [API](api.md) |
| [analyze/config.rs](../../sonara/src/analyze/config.rs) | Запрос анализа `AnalysisConfig` и готовые наборы | [API](api.md) |
| [analyze/track_analysis.rs](../../sonara/src/analyze/track_analysis.rs) | Результат `TrackAnalysis`, provenance, версия схемы | [API](api.md) |
| [analyze/input.rs](../../sonara/src/analyze/input.rs) | Вход: файл, каналы, сигнал, batch; замеры на каналах входа | [API](api.md) |
| [analyze/tables.rs](../../sonara/src/analyze/tables.rs) | Кэш таблиц прохода: банки фильтров, окно, матрица DCT | [API](api.md) |
| [analyze/frame_pass.rs](../../sonara/src/analyze/frame_pass.rs) | Проход по кадрам | [API](api.md) |
| [analyze/pipeline.rs](../../sonara/src/analyze/pipeline.rs) | Итоги по треку и сборка результата | [API](api.md) |
| [analyze/augment.rs](../../sonara/src/analyze/augment.rs) | Досчёт признаков по сохранённой записи | [API](api.md) |
| [core/mod.rs](../../sonara/src/core/mod.rs) | Организация численного ядра | [DSP](dsp.md) |
| [core/audio.rs](../../sonara/src/core/audio.rs), [core/audio/](../../sonara/src/core/audio/) | Декодирование (`decode.rs`), метаданные (`tags.rs`), ресэмплинг (`resample.rs`), чтение блоками (`stream.rs`), генераторы, автокорреляция, LPC, μ-law (`signal.rs`) | [DSP](dsp.md) |
| [core/fft.rs](../../sonara/src/core/fft.rs) | Прямые/обратные FFT, кеш планов | [DSP](dsp.md) |
| [core/spectrum.rs](../../sonara/src/core/spectrum.rs) | STFT/ISTFT, dB, PCEN, фазовый вокодер, Griffin–Lim и дополнительные спектральные преобразования | [DSP](dsp.md) |
| [core/constantq.rs](../../sonara/src/core/constantq.rs) | CQT/VQT и варианты обратного преобразования | [DSP](dsp.md) |
| [core/pitch.rs](../../sonara/src/core/pitch.rs) | YIN/pYIN, спектральные высоты и оценка строя | [DSP](dsp.md) |
| [core/harmonic.rs](../../sonara/src/core/harmonic.rs) | Интерполяция гармоник, salience и отслеживание гармоник заданного f0 | [DSP](dsp.md) |
| [core/convert.rs](../../sonara/src/core/convert.rs) | Частотные/временные шкалы, ноты и частотные весовые кривые | [DSP](dsp.md) |
| [core/notation.rs](../../sonara/src/core/notation.rs) | Музыкальная нотация, лады, svara и FJS | [DSP](dsp.md) |
| [core/intervals.rs](../../sonara/src/core/intervals.rs) | Интервальные отношения и частотные сетки | [DSP](dsp.md) |
| [dsp/mod.rs](../../sonara/src/dsp/mod.rs) | Группа базовых DSP-инструментов | [DSP](dsp.md) |
| [dsp/windows.rs](../../sonara/src/dsp/windows.rs) | Оконные функции для кадрового анализа | [DSP](dsp.md) |
| [dsp/iir.rs](../../sonara/src/dsp/iir.rs) | IIR, фильтрация вперёд/назад, каскады SOS | [DSP](dsp.md) |
| [dsp/extrema.rs](../../sonara/src/dsp/extrema.rs) | Локальные максимумы и минимумы | [DSP](dsp.md) |
| [filters.rs](../../sonara/src/filters.rs) | Банки фильтров mel/chroma и сопутствующие фильтры | [DSP](dsp.md) |
| [feature/mod.rs](../../sonara/src/feature/mod.rs) | Группа извлечения и обращения признаков | [DSP](dsp.md) |
| [feature/spectral.rs](../../sonara/src/feature/spectral.rs) | Mel/MFCC/chroma/tonnetz, спектральные статистики, RMS и ZCR | [DSP](dsp.md) |
| [feature/inverse.rs](../../sonara/src/feature/inverse.rs) | Приближённое восстановление спектра/аудио из mel/MFCC | [DSP](dsp.md#13-спектральные-признаки) |
| [feature/rhythm.rs](../../sonara/src/feature/rhythm.rs) | Темпограммы, metrogram и музыкальный размер | [Ритм](rhythm-tonality.md) |
| [onset.rs](../../sonara/src/onset.rs) | Сила атак, выбор пиков | [Ритм](rhythm-tonality.md) |
| [beat.rs](../../sonara/src/beat.rs) | Кандидаты темпа, ACF, DP beat tracking, кривая темпа и PLP | [Ритм](rhythm-tonality.md) |
| [beatgrid.rs](../../sonara/src/beatgrid.rs) | Якорь сетки, начала тактов и устойчивость междолевых интервалов | [Ритм](rhythm-tonality.md) |
| [rekordbox.rs](../../sonara/src/rekordbox.rs), [rekordbox/](../../sonara/src/rekordbox/) | Остальные пресеты сетки (`grid_mode`): ступени анализа, в `high_precision/` — нейросеть madmom | [Ритм](rhythm-tonality.md#пресеты-сетки-rekordboxrs) |
| [tonal.rs](../../sonara/src/tonal.rs) | HPCP, распознавание аккордов и сенсорный диссонанс | [Гармония](rhythm-tonality.md) |
| [perceptual.rs](../../sonara/src/perceptual.rs) | Энергия, danceability, key/Camelot, valence, acousticness | [Признаки](descriptors-models.md) и [гармония](rhythm-tonality.md) |
| [native_dynamics.rs](../../sonara/src/native_dynamics.rs) | Громкость по BS.1770 / EBU R128 по каналам, пик по отсчётам, крест-фактор, огибающая | [Признаки](descriptors-models.md) |
| [loudness_ext.rs](../../sonara/src/loudness_ext.rs) | True peak одного канала, gain | [Признаки](descriptors-models.md) |
| [mood.rs](../../sonara/src/mood.rs) | Приватная реализация эвристик настроения, экспорт через perceptual | [Признаки](descriptors-models.md) |
| [structure.rs](../../sonara/src/structure.rs) | Кривая энергии, секции по тактам (CBM; запасная — новизна Фута), intro/outro | [Структура](descriptors-models.md) |
| [similarity.rs](../../sonara/src/similarity.rs) | 48-мерный вектор, профили весов, расстояние и similarity | [Сходство](descriptors-models.md) |
| [fingerprint.rs](../../sonara/src/fingerprint.rs) | Акустический отпечаток, сериализация и сопоставление записей | [Сходство](descriptors-models.md) |
| [vocal.rs](../../sonara/src/vocal.rs) | Вокальность: действующая контрастная формула `vocalness_heuristic_v2` и историческая mel-эвристика v1 | [Вокальность](descriptors-models.md) |
| [feature/aggression.rs](../../sonara/src/feature/aggression.rs) | Четыре компонента aggression и их измерение на 22 050 Гц | [Признаки](descriptors-models.md) |
| [feature/](../../sonara/src/feature/) | По файлу на признак анализа: `chroma`, `contrast`, `frame_basics` (centroid, RMS, bandwidth, rolloff, flatness), `frame_stats` (статистики кадров, динамический диапазон), `hpss`, `mel_bands`, `mfcc`, `rhythm_levels`, `silence`, `spectral_shape`, `spectral_texture`, `stereo_field`, `tuning`, `zero_crossing` | [Признаки](descriptors-models.md) |
| [decompose.rs](../../sonara/src/decompose.rs) | HPSS, NMF, фильтрация по соседям | [DSP](dsp.md) |
| [effects.rs](../../sonara/src/effects.rs) | Изменение времени/высоты, тишина, remix и разделение мелодии | [DSP](dsp.md) |
| [segment.rs](../../sonara/src/segment.rs) | Матрицы повторяемости, cross-similarity и усиление путей | [DSP](dsp.md) |
| [sequence.rs](../../sonara/src/sequence.rs) | DTW, RQA, Viterbi, модели переходов | [DSP](dsp.md) |
| [util/mod.rs](../../sonara/src/util/mod.rs) | Экспорты общих утилит | [DSP](dsp.md) |
| [util/utils.rs](../../sonara/src/util/utils.rs) | Фреймирование, padding, нормализация, маски, работа с массивами | [DSP](dsp.md) |
| [util/matching.rs](../../sonara/src/util/matching.rs) | Сопоставление событий и интервалов | [DSP](dsp.md) |

## Модули Python-привязок

Файлы находятся в отдельном крейте; одинаковые имена с Rust-ядром не означают
повторную реализацию алгоритмов. Названия ниже — исходники, а не обещание
тождественной иерархии Python-импортов. Правила доступа описаны в [API](api.md).

| Исходник | Ответственность |
|---|---|
| [lib.rs](../../sonara-python/src/lib.rs) | Инициализация `_sonara`, версия, регистрация и верхнеуровневые экспорты |
| [analyze.rs](../../sonara-python/src/analyze.rs) | Анализ, конфигурация, batch/progress, fingerprint match, augment |
| [record_dict.rs](../../sonara-python/src/record_dict.rs) | Результат → dict и dict → результат |
| [beat.rs](../../sonara-python/src/beat.rs) | Beat tracker, tempo curve и variability |
| [onset.rs](../../sonara-python/src/onset.rs) | Атаки и выбор метода onset strength |
| [tonal.rs](../../sonara-python/src/tonal.rs) | HPCP, аккорды, дескрипторы и диссонанс |
| [similarity.rs](../../sonara-python/src/similarity.rs) | Расстояние, similarity, константы версии и профилей |
| [effects.rs](../../sonara-python/src/effects.rs) | `trim`, `split`, `split_with_constraints`, `melody_separate` |
| [filters.rs](../../sonara-python/src/filters.rs) | Mel-банк |
| [error.rs](../../sonara-python/src/error.rs) | `SonaraError` → исключения Python и категории batch-ошибок |
| [util.rs](../../sonara-python/src/util.rs) | Регистрация пока пустого `util` |
| [core/mod.rs](../../sonara-python/src/core/mod.rs) | Регистрация функций audio/convert/spectrum в общем Python-модуле `core` |
| [core/audio.rs](../../sonara-python/src/core/audio.rs) | Загрузка, ресэмплинг, генераторы, LPC, autocorrelation, μ-law, блоки |
| [core/convert.rs](../../sonara-python/src/core/convert.rs) | Конвертации, нотация, интервалы и весовые кривые |
| [core/spectrum.rs](../../sonara-python/src/core/spectrum.rs) | STFT, CQT, pitch и гармонические операции |
| [feature/mod.rs](../../sonara-python/src/feature/mod.rs) | Регистрация общего модуля `feature` |
| [feature/spectral.rs](../../sonara-python/src/feature/spectral.rs) | Mel, MFCC, chroma, centroid и RMS |
| [feature/rhythm.rs](../../sonara-python/src/feature/rhythm.rs) | `tempo`, `metrogram`, `detect_time_signature` внутри `feature` |

## Чистый Python

| Файл | Назначение |
|---|---|
| [__init__.py](../../python/sonara/__init__.py) | Фасад: результаты `TrackAnalysis`, обёртка similarity |
| [__init__.pyi](../../python/sonara/__init__.pyi) | Поддерживаемые вручную аннотации; runtime уточняется по привязкам |
| [_result.py](../../python/sonara/_result.py) | Наследник `dict`, `.failed`, `repr` и `.print()` |
| [display.py](../../python/sonara/display.py) | Matplotlib-отображение матриц/волны и форматирование осей |

## Зависимости и служебные части

[Workspace manifest](../../Cargo.toml) фиксирует численный стек: `ndarray`
для массивов, `rustfft`/`realfft` для FFT, `rayon` для параллелизма, `rubato`
для ресэмплинга, `symphonia = 0.6.1` и Hound для декодирования.
[vendor/hound-3.5.1](../../vendor/hound-3.5.1/) содержит исправление выравнивания
RIFF-чанков нечётной длины. Это внешняя библиотека с локальной поправкой,
а не ещё одно семейство MIR-алгоритмов SONARA.

[Тесты Rust](../../sonara/tests/) включают синтетическую проверку точности;
модульные тесты расположены рядом с реализацией. [Python-тесты](../../tests/)
проверяют привязки и контракты. [Примеры Rust](../../sonara/examples/) содержат
оценщики точности. [Benchmarks](../../sonara/benches/) измеряют скорость.
[Служебные скрипты](../../scripts/) управляют проверками API и сборки пакета.
Эти каталоги не входят в runtime API музыкального анализа.

## Границы интерпретации

Высокая `grid_stability` говорит о ровных интервалах между ударами, но не
исключает синкопированный рисунок. `instrumentalness` означает отсутствие
выраженного вокала, а не наличие живых инструментов. `similarity` ищет похожее
звучание, тогда как fingerprint сопоставляет одну запись в разных файлах.
`mood_aggressive` — эвристика настроения; компоненты `aggression_*` —
отдельные измерения сигнала. Значения `[0, 1]` не становятся
вероятностями только из-за своего диапазона.

Результаты зависят от содержимого, параметров и версии алгоритма. На тишине,
атональном материале и слабом ритме часть выводов не имеет музыкальной опоры.
Используйте confidence и возможность отказа, а не превращайте любую численную
оценку в безусловную метку. Точность на собственной коллекции проверяется
по ручной разметке; старые результаты benchmark не гарантируют её автоматически.

Нормативные правила хранения и совместимости находятся в
[consumer-contract.md](../consumer-contract.md). Этот русский справочник
поясняет их, но не создаёт второй независимый контракт.

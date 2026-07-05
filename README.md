# recs-fallback — резервный контур рекомендаций (TravelTech)

Кейс: «Опять сломали ML». Сервис персонализированных рекомендаций (отели,
активности, маршруты) с **полноценным резервным контуром**, который включается
при (T1) отказе ML-сервиса, (T2) задержке > 3с, (T3) низком confidence — и
обеспечивает непрерывность UX только на внутренних данных.

## Архитектура

```mermaid
flowchart TD
    C[Client] -->|GET /v1/recommendations| API[FastAPI Router]
    API --> ORCH[Orchestrator per-surface]
    ORCH --> CB{Circuit Breaker<br/>+ Bulkhead + double timeout}
    CB -->|CLOSED / probe| ML[MLClient: httpx streaming<br/>gpt-oss-20b, OpenAI-compatible]
    CB -->|OPEN — skip| FB
    ML --> GATE[Confidence Gate + Blender + MMR]
    GATE -->|need backfill| FB[Fallback Cascade]
    FB --> T1[Tier 1: personal<br/>content-based + item-item CF]
    T1 -->|empty| T2[Tier 2: segmented popularity<br/>geo × season × trip_type]
    T2 -->|empty| T3[Tier 3: static curated]
    subgraph OFFLINE[Scheduled workers — не в user-path]
        POP[popularity rollups] --> V[(materialized views)]
        COOC[item-item co-occurrence] --> V
        PROF[profile vectors] --> V
    end
    T1 --- V
    T2 --- V
```

Ключевые решения (обоснования — в докстрингах модулей):

- **Fallback — in-process модуль**, не микросервис: резерв обязан быть надёжнее
  того, что подстраховывает; сетевой хоп добавил бы собственную точку отказа.
- **Per-surface деградация**: `hotels`/`activities`/`routes` проходят каскад
  независимо — отказ ML по одному домену не роняет остальные в fallback.
- **Двойной таймаут** (§7.2): soft 2.2с фиксирует частичный стриминговый ответ
  (`partial=True`, добор из каскада), hard 3.0с — жёсткий обрыв.
- **Circuit breaker** с гистерезисом: half-open probe'ы, N успехов подряд для
  закрытия, экспоненциальный backoff с cap — «мигающий» ML не вызывает дрожи
  выдачи. Bulkhead не ставит запросы в очередь: занято — мгновенно fallback.
- **Confidence**: приоритетный источник — retrieval-score RAG-пайплайна,
  self-reported LLM-оценка только как запасной сигнал (LLM плохо откалиброваны);
  хук калибровки (isotonic/Platt по историческому CTR) — `app/ml/confidence.py`.
  Гейт: per-item порог 0.55 + агрегатное правило (мало выживших / низкая медиана).

### ⚠️ Ограничение кейса (P.S.)

**Предсказания ML не кэшируются и не пре-вычисляются** — интересы быстро
устаревают. Пре-вычисляются только **не-ML агрегаты** внутренних данных
(попы бронирований со сглаживанием Wilson/Bayes, item-item co-occurrence по
lift, профильные векторы с экспоненциальным затуханием) — это описательная
статистика, а не выходы модели; она питает Tier 1/2 и живёт в витринах,
которые обновляют scheduled workers вне user-path. Shadow-лог — это запись
*уже отданных* живых ответов для офлайн-оценки, а не кэш.

## Запуск

```bash
# docker (app + fake-ml + postgres + redis)
docker compose up --build
curl -i "localhost:8000/v1/recommendations?user_id=alice&geo=PAR&trip_type=leisure"

# локально
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn fake_ml.app:app --port 8001 &
RECS_ML_BASE_URL=http://localhost:8001 .venv/bin/uvicorn app.main:app_factory --factory --port 8000
```

Демо-данные: пользователи `alice` (люкс/культура, PAR), `bob` (бюджет/хайкинг,
TOK), `carol` (семья, ROM), `dave` (cold start), регионы `PAR|ROM|TOK`.
Режим обслуживания каждого surface — в заголовке ответа `X-Rec-Mode`
(например `hotels=ml;activities=fallback;routes=blended`), тело для UI seamless.

## Как воспроизвести каждый сценарий деградации

Профиль поведения fake-ml задаётся env `FAKE_ML_PROFILE` (или заголовком
`X-Fake-Profile` при прямом вызове fake-ml):

| Сценарий | Команда | Ожидание |
|----------|---------|----------|
| T1: ML down | `FAKE_ML_PROFILE=error docker compose up -d --force-recreate fake-ml` | 4-5 запросов → CB open, `X-Rec-Mode: *=fallback`, выдача непустая, персонализация Tier 1 сохранена |
| T2: hard timeout | `FAKE_ML_PROFILE=dead_slow …` | ответ ~3.0с, `fallback`, метрика `trigger="timeout_hard"` |
| T2: частичный ML | `FAKE_ML_PROFILE=slow_partial …` | ответ ~2.2с, `blended`: топ-3 из ML + добор каскадом |
| T3: low confidence | `FAKE_ML_PROFILE=low_conf …` | все item'ы срезаны гейтом → `fallback`, `trigger="low_confidence"` |
| Смешанный confidence | `FAKE_ML_PROFILE=mixed_conf …` | `blended`: уверенный топ ML остаётся |
| Flapping | `FAKE_ML_PROFILE=flapping …` | CB не закрывается, cooldown растёт (backoff), выдача стабильно fallback |
| Восстановление | вернуть `healthy` | после cooldown 3 успешных probe → CLOSED, `*=ml` |
| Группа | `…&group_members=alice,bob,dave` | агрегация least-misery, бюджет по минимуму |
| Cold start | `…user_id=dave` или без `user_id` | Tier 2 (гео/сезон/тип) → Tier 3 |

Тот же полигон одной командой (все триггеры + восстановление):

```bash
.venv/bin/pytest tests/chaos -q          # 11 сценариев, ~4с
.venv/bin/pytest tests -q                # весь набор: 105 тестов (5 postgres — skip без БД)
.venv/bin/ruff check app fake_ml tests scripts && .venv/bin/mypy app fake_ml scripts
```

## Наблюдаемость и офлайн-оценка качества fallback

- **Метрики** `/metrics`: `rec_requests_total{surface,mode}`,
  `rec_degradation_total{surface,trigger}`, `rec_latency_seconds`,
  `circuit_breaker_state`, `fallback_tier_used_total`,
  `materialized_view_age_seconds`, `ml_confidence` (мониторинг калибровки).
- **Структурные логи** (structlog): `correlation_id`, surface, mode, triggers,
  латентности, состояние CB.
- **Shadow-режим**: пока ML здоров, для сэмпла запросов вне user-path
  считается «что вернул бы fallback», пара пишется в `shadow_log.jsonl`.
  Оценка:

```bash
.venv/bin/python scripts/eval_shadow.py shadow_log.jsonl --k 5
# shadow pairs: N
#   hotels   nDCG@5=…  overlap@5=…
```

nDCG@k использует ML-ранжирование как «серебряную истину»; долгосрочно
сравнивается онлайн-конверсия (CTR/booking) режимов `ml` vs `fallback` vs
`blended`, когда fallback реально играл.

- **SLO** (§13.4): p95 латентности fallback < 300мс (bench-тест в
  `tests/chaos`, маркер `bench`), алерты на долю fallback-трафика и на
  `circuit_breaker_state == OPEN` дольше Y минут.

## Production

Демо по умолчанию (`RECS_REPO_BACKEND=in_memory`) — детерминированный сид без
внешних зависимостей, для локального прогона и тестов. Для реального
разворачивания:

**1. Персистентность.** `RECS_REPO_BACKEND=postgres` переключает
`ProfileRepository`/`EventRepository`/`CatalogRepository` на asyncpg-реализации
(`app/data/postgres.py`) за теми же Protocol-интерфейсами — оркестратор и
каскад об этом не знают. Схема создаётся идемпотентно на старте
(`CREATE TABLE IF NOT EXISTS`) — соразмерно объёму кейса (§2: деплой/инфра вне
скоупа); в реальном роллауте замените на нормальные миграции (Alembic).
Разово засеять демо-данными:

```bash
RECS_REPO_BACKEND=postgres docker compose up -d
docker compose exec app python scripts/seed_postgres.py
```

Без сида на постгресе Tier 1/2 будут пустыми (нет истории/популярности), и
каскад корректно осядет на Tier 3 (static) — это ожидаемое поведение при
пустой БД, не баг.

**2. Общее состояние circuit breaker.** По умолчанию CB — per-instance
(`RECS_CB_STATE_STORE=in_memory`), с jitter на probe'ах, чтобы инстансы не
били ML залпом. При горизонтальном масштабировании переключите на
`RECS_CB_STATE_STORE=redis` — тогда все инстансы шарят состояние CB через
Redis (`RECS_REDIS_URL`), и одно открытие цепи мгновенно видно всему флоту.

**3. Калибровка confidence.** `RECS_ML_CALIBRATION_POINTS_PATH=/path/to/points.json`
подключает `PiecewiseLinearCalibrator` — монотонную кусочно-линейную кривую
`[[raw, calibrated], ...]`, полученную офлайн (isotonic/Platt по историческому
CTR/конверсии). Без неё используется identity-маппинг (см. DS-примечание в
`app/ml/confidence.py` — self-reported LLM-confidence сама по себе плохо
откалибрована).

**4. Стратегии.** `blend_strategy` (`ml_first` default | `interleave`) и
`group_strategy` (`least_misery` default | `average` + `group_initiator_weight`)
— конфигурируемые, реально меняют выдачу (см. `tests/unit/test_blender.py`,
`tests/unit/test_group_strategy.py` — там же математически проверенные кейсы
расхождения между стратегиями).

**5. Логи и graceful shutdown.** `RECS_LOG_JSON=true` — структурные JSON-логи
вместо консольных (уже включено в docker-compose для `app`). SIGTERM
корректно останавливает scheduler, дожидается shadow-логгера, закрывает
httpx-клиент ML и (если backend=postgres) пул соединений — без зависших
процессов.

**6. CI.** `.github/workflows/ci.yml` — ruff + mypy + полный `pytest tests`
на каждый push/PR, с реальным Postgres-сервисом (не мок), так что тесты из
`tests/integration/test_postgres.py` действительно гоняются, а не скипаются.

## Структура

```
app/
├── main.py                  # DI-сборка, lifespan (fail-fast конфиг, async pool), /health /ready /metrics
├── config.py                # pydantic-settings, валидация на старте
├── domain.py                # RecQuery, Candidate, season_of
├── api/                     # роутер + публичные схемы, X-Rec-Mode
├── orchestrator/            # per-surface оркестрация; blender (дедуп + MMR + interleave)
├── ml/                      # httpx-клиент (стриминг, soft/hard), confidence + calibration, контракты
├── resilience/              # circuit breaker, state store (InMemory|Redis), bulkhead
├── fallback/                # cascade, Tier1 personal, Tier2 popularity, Tier3 static, группы
├── data/                    # репозитории (Protocol, in-memory + postgres), витрины, scoring, seed
├── workers/                 # popularity / cooccurrence / profile jobs (APScheduler)
└── observability/           # structlog, Prometheus, shadow-режим
fake_ml/                     # OpenAI-совместимый фейк с профилями поведения
tests/{unit,integration,chaos}
scripts/
├── eval_shadow.py           # nDCG/overlap по shadow-датасету
└── seed_postgres.py         # разовый сид demo-данных в Postgres
.github/workflows/ci.yml     # ruff + mypy + pytest (с реальным Postgres-сервисом)
```

Отклонения от структуры ТЗ (§15), осознанные: `app/domain.py` (общие
dataclass'ы, чтобы fallback не импортировал из orchestrator);
`fake_ml/profiles.py` (один источник правды о профилях поведения для compose
и тестов); `tests/fakes.py` (стриминговый httpx-transport — ASGITransport
буферизует ответ целиком и не позволяет честно тестировать таймауты).

#include "llm_proxy.h"
#include "mimi_config.h"
#include "proxy/http_proxy.h"

#include <string.h>
#include <stdlib.h>
#include <time.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_http_client.h"
#include "esp_crt_bundle.h"
#include "esp_heap_caps.h"
#include "nvs.h"
#include "cJSON.h"

static const char *TAG = "llm";

#define LLM_API_KEY_MAX_LEN 320
#define LLM_MODEL_MAX_LEN   64
#define LLM_DUMP_MAX_BYTES   (16 * 1024)
#define LLM_DUMP_CHUNK_BYTES 320
#define LLM_OPENROUTER_FALLBACK_COUNT 2

static char s_api_key[LLM_API_KEY_MAX_LEN] = {0};
static char s_model[LLM_MODEL_MAX_LEN] = MIMI_LLM_DEFAULT_MODEL;
static char s_provider[16] = MIMI_LLM_PROVIDER_DEFAULT;

static const char *s_openrouter_fallback_models[LLM_OPENROUTER_FALLBACK_COUNT] = {
    "openai/gpt-oss-20b:free",
    "minimax/minimax-m2.5:free",
};

typedef struct {
    const char *name;
    const char *url;
    const char *host;
    const char *path;
    bool uses_openai_schema;
    bool uses_bearer_auth;
} llm_provider_cfg_t;

static const llm_provider_cfg_t s_provider_cfgs[] = {
    {
        .name = "anthropic",
        .url = MIMI_LLM_API_URL,
        .host = "api.anthropic.com",
        .path = "/v1/messages",
        .uses_openai_schema = false,
        .uses_bearer_auth = false,
    },
    {
        .name = "openai",
        .url = MIMI_OPENAI_API_URL,
        .host = "api.openai.com",
        .path = "/v1/chat/completions",
        .uses_openai_schema = true,
        .uses_bearer_auth = true,
    },
    {
        .name = "openrouter",
        .url = MIMI_OPENROUTER_API_URL,
        .host = "openrouter.ai",
        .path = "/v1/chat/completions",
        .uses_openai_schema = true,
        .uses_bearer_auth = true,
    },
};

static const llm_provider_cfg_t *llm_get_provider_cfg(void)
{
    for (size_t i = 0; i < sizeof(s_provider_cfgs) / sizeof(s_provider_cfgs[0]); i++) {
        if (strcmp(s_provider, s_provider_cfgs[i].name) == 0) {
            return &s_provider_cfgs[i];
        }
    }
    return &s_provider_cfgs[0]; /* anthropic fallback */
}

static bool llm_time_is_valid(void)
{
    return time(NULL) >= (time_t)MIMI_LLM_MIN_VALID_EPOCH;
}

static bool model_looks_openrouter(const char *model)
{
    /* OpenRouter model IDs are usually vendor/model, e.g. minimax/minimax-m2.5:free */
    return model && strchr(model, '/') != NULL;
}

static bool api_key_looks_openrouter(const char *api_key)
{
    /* Common OpenRouter key prefix: sk-or-... */
    return api_key && strncmp(api_key, "sk-or-", 6) == 0;
}

static void llm_log_payload(const char *label, const char *payload)
{
    if (!payload) {
        ESP_LOGI(TAG, "%s: <null>", label);
        return;
    }

    size_t total = strlen(payload);
#if MIMI_LLM_LOG_VERBOSE_PAYLOAD
    size_t shown = total > LLM_DUMP_MAX_BYTES ? LLM_DUMP_MAX_BYTES : total;
    ESP_LOGI(TAG, "%s (%u bytes)%s",
             label,
             (unsigned)total,
             (shown < total) ? " [truncated]" : "");

    char chunk[LLM_DUMP_CHUNK_BYTES + 1];
    for (size_t off = 0; off < shown; off += LLM_DUMP_CHUNK_BYTES) {
        size_t n = shown - off;
        if (n > LLM_DUMP_CHUNK_BYTES) {
            n = LLM_DUMP_CHUNK_BYTES;
        }
        memcpy(chunk, payload + off, n);
        chunk[n] = '\0';
        ESP_LOGI(TAG, "%s[%u]: %s", label, (unsigned)off, chunk);
    }
#else
    if (MIMI_LLM_LOG_PREVIEW_BYTES > 0) {
        size_t shown = total > MIMI_LLM_LOG_PREVIEW_BYTES ? MIMI_LLM_LOG_PREVIEW_BYTES : total;
        char preview[MIMI_LLM_LOG_PREVIEW_BYTES + 1];
        memcpy(preview, payload, shown);
        preview[shown] = '\0';
        for (size_t i = 0; i < shown; i++) {
            if (preview[i] == '\n' || preview[i] == '\r' || preview[i] == '\t') {
                preview[i] = ' ';
            }
        }
        ESP_LOGI(TAG, "%s (%u bytes): %s%s",
                 label,
                 (unsigned)total,
                 preview,
                 (shown < total) ? " ..." : "");
    } else {
        ESP_LOGI(TAG, "%s (%u bytes)", label, (unsigned)total);
    }
#endif
}

static void safe_copy(char *dst, size_t dst_size, const char *src)
{
    if (!dst || dst_size == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t n = strnlen(src, dst_size - 1);
    memcpy(dst, src, n);
    dst[n] = '\0';
}

/* ── Response buffer ──────────────────────────────────────────── */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} resp_buf_t;

static esp_err_t resp_buf_init(resp_buf_t *rb, size_t initial_cap)
{
    rb->data = heap_caps_calloc(1, initial_cap, MALLOC_CAP_SPIRAM);
    if (!rb->data) return ESP_ERR_NO_MEM;
    rb->len = 0;
    rb->cap = initial_cap;
    return ESP_OK;
}

static esp_err_t resp_buf_append(resp_buf_t *rb, const char *data, size_t len)
{
    while (rb->len + len >= rb->cap) {
        size_t new_cap = rb->cap * 2;
        char *tmp = heap_caps_realloc(rb->data, new_cap, MALLOC_CAP_SPIRAM);
        if (!tmp) return ESP_ERR_NO_MEM;
        rb->data = tmp;
        rb->cap = new_cap;
    }
    memcpy(rb->data + rb->len, data, len);
    rb->len += len;
    rb->data[rb->len] = '\0';
    return ESP_OK;
}

static void resp_buf_free(resp_buf_t *rb)
{
    free(rb->data);
    rb->data = NULL;
    rb->len = 0;
    rb->cap = 0;
}

/* ── Chunked transfer encoding decoder ───────────────────────── */

static void resp_buf_decode_chunked(resp_buf_t *rb)
{
    if (!rb->data || rb->len == 0) return;

    /* Quick check: if body starts with '{' or '[', it's not chunked */
    size_t i = 0;
    while (i < rb->len && (rb->data[i] == ' ' || rb->data[i] == '\t')) i++;
    if (i < rb->len && (rb->data[i] == '{' || rb->data[i] == '[')) return;

    /* Try to decode chunked encoding in-place */
    char *src = rb->data;
    char *dst = rb->data;
    char *end = rb->data + rb->len;

    while (src < end) {
        /* Parse hex chunk size */
        char *line_end = strstr(src, "\r\n");
        if (!line_end) break;

        unsigned long chunk_size = strtoul(src, NULL, 16);
        if (chunk_size == 0) break;  /* terminal chunk */

        src = line_end + 2;  /* skip past \r\n after size */

        if (src + chunk_size > end) {
            /* Incomplete chunk, copy what we have */
            size_t avail = end - src;
            memmove(dst, src, avail);
            dst += avail;
            break;
        }

        memmove(dst, src, chunk_size);
        dst += chunk_size;
        src += chunk_size;

        /* Skip trailing \r\n after chunk data */
        if (src + 2 <= end && src[0] == '\r' && src[1] == '\n') {
            src += 2;
        }
    }

    rb->len = dst - rb->data;
    rb->data[rb->len] = '\0';
}

/* ── HTTP event handler (for esp_http_client direct path) ─────── */

static esp_err_t http_event_handler(esp_http_client_event_t *evt)
{
    resp_buf_t *rb = (resp_buf_t *)evt->user_data;
    if (evt->event_id == HTTP_EVENT_ON_DATA) {
        resp_buf_append(rb, (const char *)evt->data, evt->data_len);
    }
    return ESP_OK;
}

/* ── Provider helpers ──────────────────────────────────────────── */

static bool provider_is_openai(void)
{
    return llm_get_provider_cfg()->uses_openai_schema;
}

static bool provider_is_openrouter(void)
{
    return strcmp(s_provider, "openrouter") == 0;
}

static const char *llm_api_url(void)
{
    return llm_get_provider_cfg()->url;
}

static const char *llm_api_host(void)
{
    return llm_get_provider_cfg()->host;
}

static const char *llm_api_path(void)
{
    return llm_get_provider_cfg()->path;
}

static void llm_apply_http_auth_headers(esp_http_client_handle_t client)
{
    const llm_provider_cfg_t *cfg = llm_get_provider_cfg();
    if (cfg->uses_bearer_auth) {
        if (s_api_key[0]) {
            char auth[LLM_API_KEY_MAX_LEN + 16];
            snprintf(auth, sizeof(auth), "Bearer %s", s_api_key);
            esp_http_client_set_header(client, "Authorization", auth);
        }
        if (strcmp(cfg->name, "openrouter") == 0) {
            esp_http_client_set_header(client, "HTTP-Referer", "https://github.com/mimiclaw");
            esp_http_client_set_header(client, "X-Title", "MimiClaw");
        }
    } else {
        esp_http_client_set_header(client, "x-api-key", s_api_key);
        esp_http_client_set_header(client, "anthropic-version", MIMI_LLM_API_VERSION);
    }
}

/* ── Init ─────────────────────────────────────────────────────── */

esp_err_t llm_proxy_init(void)
{
    /* Start with build-time defaults */
    if (MIMI_SECRET_API_KEY[0] != '\0') {
        safe_copy(s_api_key, sizeof(s_api_key), MIMI_SECRET_API_KEY);
    }
    if (MIMI_SECRET_MODEL[0] != '\0') {
        safe_copy(s_model, sizeof(s_model), MIMI_SECRET_MODEL);
    }
    if (MIMI_SECRET_MODEL_PROVIDER[0] != '\0') {
        safe_copy(s_provider, sizeof(s_provider), MIMI_SECRET_MODEL_PROVIDER);
    }

    /* NVS overrides take highest priority (set via CLI) */
    nvs_handle_t nvs;
    if (nvs_open(MIMI_NVS_LLM, NVS_READONLY, &nvs) == ESP_OK) {
        char tmp[LLM_API_KEY_MAX_LEN] = {0};
        size_t len = sizeof(tmp);
        if (nvs_get_str(nvs, MIMI_NVS_KEY_API_KEY, tmp, &len) == ESP_OK && tmp[0]) {
            safe_copy(s_api_key, sizeof(s_api_key), tmp);
        }
        char model_tmp[LLM_MODEL_MAX_LEN] = {0};
        len = sizeof(model_tmp);
        if (nvs_get_str(nvs, MIMI_NVS_KEY_MODEL, model_tmp, &len) == ESP_OK && model_tmp[0]) {
            safe_copy(s_model, sizeof(s_model), model_tmp);
        }
        char provider_tmp[16] = {0};
        len = sizeof(provider_tmp);
        if (nvs_get_str(nvs, MIMI_NVS_KEY_PROVIDER, provider_tmp, &len) == ESP_OK && provider_tmp[0]) {
            safe_copy(s_provider, sizeof(s_provider), provider_tmp);
        }
        nvs_close(nvs);
    }

    /* Auto-fix common misconfiguration:
     * model/api-key indicates OpenRouter, but provider still left as anthropic default.
     */
    if (strcmp(s_provider, "anthropic") == 0 &&
        (model_looks_openrouter(s_model) || api_key_looks_openrouter(s_api_key))) {
        safe_copy(s_provider, sizeof(s_provider), "openrouter");
        ESP_LOGW(TAG,
                 "Provider auto-switched to openrouter (model/key suggests OpenRouter). "
                 "You can override via CLI: set_model_provider anthropic|openai|openrouter");
    }

    if (s_api_key[0]) {
        ESP_LOGI(TAG, "LLM proxy initialized (provider: %s, model: %s)", s_provider, s_model);
    } else {
        ESP_LOGW(TAG, "No API key. Use CLI: set_api_key <KEY>");
    }
    return ESP_OK;
}

/* ── Direct path: esp_http_client ───────────────────────────── */

static esp_err_t llm_http_direct(const char *post_data, resp_buf_t *rb, int *out_status)
{
    esp_http_client_config_t config = {
        .url = llm_api_url(),
        .event_handler = http_event_handler,
        .user_data = rb,
        .timeout_ms = 120 * 1000,
        .buffer_size = 4096,
        .buffer_size_tx = 4096,
        .crt_bundle_attach = esp_crt_bundle_attach,
    };

    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (!client) return ESP_FAIL;

    esp_http_client_set_method(client, HTTP_METHOD_POST);
    esp_http_client_set_header(client, "Content-Type", "application/json");
    llm_apply_http_auth_headers(client);
    
    esp_http_client_set_post_field(client, post_data, strlen(post_data));

    esp_err_t err = esp_http_client_perform(client);
    *out_status = esp_http_client_get_status_code(client);
    esp_http_client_cleanup(client);
    return err;
}

/* ── Proxy path: manual HTTP over CONNECT tunnel ────────────── */

static esp_err_t llm_http_via_proxy(const char *post_data, resp_buf_t *rb, int *out_status)
{
    proxy_conn_t *conn = proxy_conn_open(llm_api_host(), 443, 30000);
    if (!conn) return ESP_ERR_HTTP_CONNECT;

    int body_len = strlen(post_data);
    char header[1024];
    int hlen = 0;
    
    /* Build HTTP headers based on provider */
    if (strcmp(s_provider, "openai") == 0) {
        hlen = snprintf(header, sizeof(header),
            "POST %s HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Content-Type: application/json\r\n"
            "Authorization: Bearer %s\r\n"
            "Content-Length: %d\r\n"
            "Connection: close\r\n\r\n",
            llm_api_path(), llm_api_host(), s_api_key, body_len);
    } else if (strcmp(s_provider, "openrouter") == 0) {
        hlen = snprintf(header, sizeof(header),
            "POST %s HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Content-Type: application/json\r\n"
            "Authorization: Bearer %s\r\n"
            "HTTP-Referer: https://github.com/mimiclaw\r\n"
            "X-Title: MimiClaw\r\n"
            "Content-Length: %d\r\n"
            "Connection: close\r\n\r\n",
            llm_api_path(), llm_api_host(), s_api_key, body_len);
    } else {
        hlen = snprintf(header, sizeof(header),
            "POST %s HTTP/1.1\r\n"
            "Host: %s\r\n"
            "Content-Type: application/json\r\n"
            "x-api-key: %s\r\n"
            "anthropic-version: %s\r\n"
            "Content-Length: %d\r\n"
            "Connection: close\r\n\r\n",
            llm_api_path(), llm_api_host(), s_api_key, MIMI_LLM_API_VERSION, body_len);
    }

    if (proxy_conn_write(conn, header, hlen) < 0 ||
        proxy_conn_write(conn, post_data, body_len) < 0) {
        proxy_conn_close(conn);
        return ESP_ERR_HTTP_WRITE_DATA;
    }

    /* Read full response into buffer */
    char tmp[4096];
    while (1) {
        int n = proxy_conn_read(conn, tmp, sizeof(tmp), 120000);
        if (n <= 0) break;
        if (resp_buf_append(rb, tmp, n) != ESP_OK) break;
    }
    proxy_conn_close(conn);

    /* Parse status line */
    *out_status = 0;
    if (rb->len > 5 && strncmp(rb->data, "HTTP/", 5) == 0) {
        const char *sp = strchr(rb->data, ' ');
        if (sp) *out_status = atoi(sp + 1);
    }

    /* Strip HTTP headers, keep body only */
    char *body = strstr(rb->data, "\r\n\r\n");
    if (body) {
        body += 4;
        size_t blen = rb->len - (body - rb->data);
        memmove(rb->data, body, blen);
        rb->len = blen;
        rb->data[rb->len] = '\0';
    }

    /* Decode chunked transfer encoding if present */
    resp_buf_decode_chunked(rb);

    return ESP_OK;
}

static esp_err_t llm_preflight_check(void)
{
    if (s_api_key[0] == '\0') {
        ESP_LOGE(TAG, "LLM preflight failed: API key is empty");
        return ESP_ERR_INVALID_STATE;
    }

    if (!llm_time_is_valid()) {
        ESP_LOGE(TAG,
                 "LLM preflight failed: system time invalid (epoch=%lld < %d). "
                 "TLS cert verification may fail",
                 (long long)time(NULL),
                 (int)MIMI_LLM_MIN_VALID_EPOCH);
        return ESP_ERR_INVALID_STATE;
    }

    return ESP_OK;
}

static bool llm_should_retry(esp_err_t err, int status)
{
    if (err != ESP_OK) {
        return (err == ESP_ERR_HTTP_CONNECT ||
                err == ESP_ERR_HTTP_FETCH_HEADER ||
                err == ESP_ERR_HTTP_EAGAIN ||
                err == ESP_ERR_HTTP_CONNECTION_CLOSED ||
                err == ESP_ERR_HTTP_WRITE_DATA ||
                err == ESP_ERR_TIMEOUT);
    }

    if (status == 408 || status == 425 || status == 429) return true;
    if (status >= 500 && status < 600) return true;
    return false;
}

static esp_err_t llm_http_call(const char *post_data, resp_buf_t *rb, int *out_status);

static int llm_retry_backoff_ms(int attempt)
{
    int ms = MIMI_LLM_HTTP_RETRY_BASE_MS;
    for (int i = 1; i < attempt; i++) {
        if (ms >= MIMI_LLM_HTTP_RETRY_MAX_MS / 2) {
            ms = MIMI_LLM_HTTP_RETRY_MAX_MS;
            break;
        }
        ms *= 2;
    }
    if (ms > MIMI_LLM_HTTP_RETRY_MAX_MS) ms = MIMI_LLM_HTTP_RETRY_MAX_MS;
    return ms;
}

static esp_err_t llm_http_call_with_retry(const char *post_data, resp_buf_t *rb, int *out_status)
{
    esp_err_t last_err = ESP_FAIL;
    int status = 0;

    for (int attempt = 1; attempt <= (MIMI_LLM_HTTP_RETRY_MAX + 1); attempt++) {
        rb->len = 0;
        if (rb->data && rb->cap > 0) rb->data[0] = '\0';
        status = 0;

        last_err = llm_http_call(post_data, rb, &status);
        *out_status = status;

        if (!llm_should_retry(last_err, status)) {
            return last_err;
        }

        if (attempt > MIMI_LLM_HTTP_RETRY_MAX) {
            return last_err;
        }

        int backoff_ms = llm_retry_backoff_ms(attempt);
        ESP_LOGW(TAG,
                 "LLM call retry %d/%d after err=%s status=%d provider=%s host=%s backoff=%dms",
                 attempt,
                 MIMI_LLM_HTTP_RETRY_MAX,
                 esp_err_to_name(last_err),
                 status,
                 s_provider,
                 llm_api_host(),
                 backoff_ms);
        vTaskDelay(pdMS_TO_TICKS(backoff_ms));
    }

    return last_err;
}

/* ── Shared HTTP dispatch ─────────────────────────────────────── */

static esp_err_t llm_http_call(const char *post_data, resp_buf_t *rb, int *out_status)
{
    if (http_proxy_is_enabled()) {
        return llm_http_via_proxy(post_data, rb, out_status);
    } else {
        return llm_http_direct(post_data, rb, out_status);
    }
}

typedef enum {
    LLM_ATTEMPT_OUTCOME_SUCCESS = 0,
    LLM_ATTEMPT_OUTCOME_RETRY_SAME_MODEL,
    LLM_ATTEMPT_OUTCOME_TRY_NEXT_MODEL,
    LLM_ATTEMPT_OUTCOME_FAIL,
} llm_attempt_outcome_t;

static bool llm_model_in_list(const char *model, const char **models, size_t count)
{
    if (!model || !model[0]) return false;
    for (size_t i = 0; i < count; i++) {
        if (models[i] && strcmp(model, models[i]) == 0) {
            return true;
        }
    }
    return false;
}

static size_t llm_collect_model_candidates(const char **models, size_t max_models)
{
    size_t count = 0;
    if (max_models == 0) return 0;

    models[count++] = s_model;
    if (!provider_is_openrouter()) return count;

    for (size_t i = 0; i < LLM_OPENROUTER_FALLBACK_COUNT && count < max_models; i++) {
        const char *candidate = s_openrouter_fallback_models[i];
        if (!candidate || !candidate[0]) continue;
        if (llm_model_in_list(candidate, models, count)) continue;
        models[count++] = candidate;
    }
    return count;
}

static llm_attempt_outcome_t llm_classify_attempt_result(esp_err_t err,
                                                         int status,
                                                         bool parse_failed,
                                                         bool empty_response)
{
    if (err != ESP_OK) {
        return llm_should_retry(err, status) ? LLM_ATTEMPT_OUTCOME_TRY_NEXT_MODEL
                                             : LLM_ATTEMPT_OUTCOME_FAIL;
    }

    if (status != 200) {
        return llm_should_retry(err, status) ? LLM_ATTEMPT_OUTCOME_TRY_NEXT_MODEL
                                             : LLM_ATTEMPT_OUTCOME_FAIL;
    }

    if (parse_failed || empty_response) {
        return LLM_ATTEMPT_OUTCOME_TRY_NEXT_MODEL;
    }

    return LLM_ATTEMPT_OUTCOME_SUCCESS;
}

static cJSON *convert_tools_openai(const char *tools_json)
{
    if (!tools_json) return NULL;
    cJSON *arr = cJSON_Parse(tools_json);
    if (!arr || !cJSON_IsArray(arr)) {
        cJSON_Delete(arr);
        return NULL;
    }
    cJSON *out = cJSON_CreateArray();
    cJSON *tool;
    cJSON_ArrayForEach(tool, arr) {
        cJSON *name = cJSON_GetObjectItem(tool, "name");
        cJSON *desc = cJSON_GetObjectItem(tool, "description");
        cJSON *schema = cJSON_GetObjectItem(tool, "input_schema");
        if (!name || !cJSON_IsString(name)) continue;

        cJSON *func = cJSON_CreateObject();
        cJSON_AddStringToObject(func, "name", name->valuestring);
        if (desc && cJSON_IsString(desc)) {
            cJSON_AddStringToObject(func, "description", desc->valuestring);
        }
        if (schema) {
            cJSON_AddItemToObject(func, "parameters", cJSON_Duplicate(schema, 1));
        }

        cJSON *wrap = cJSON_CreateObject();
        cJSON_AddStringToObject(wrap, "type", "function");
        cJSON_AddItemToObject(wrap, "function", func);
        cJSON_AddItemToArray(out, wrap);
    }
    cJSON_Delete(arr);
    return out;
}

static cJSON *convert_messages_openai(const char *system_prompt, cJSON *messages)
{
    cJSON *out = cJSON_CreateArray();
    if (system_prompt && system_prompt[0]) {
        cJSON *sys = cJSON_CreateObject();
        cJSON_AddStringToObject(sys, "role", "system");
        cJSON_AddStringToObject(sys, "content", system_prompt);
        cJSON_AddItemToArray(out, sys);
    }

    if (!messages || !cJSON_IsArray(messages)) return out;

    cJSON *msg;
    cJSON_ArrayForEach(msg, messages) {
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !cJSON_IsString(role)) continue;

        if (content && cJSON_IsString(content)) {
            cJSON *m = cJSON_CreateObject();
            cJSON_AddStringToObject(m, "role", role->valuestring);
            cJSON_AddStringToObject(m, "content", content->valuestring);
            cJSON_AddItemToArray(out, m);
            continue;
        }

        if (!content || !cJSON_IsArray(content)) continue;

        if (strcmp(role->valuestring, "assistant") == 0) {
            cJSON *m = cJSON_CreateObject();
            cJSON_AddStringToObject(m, "role", "assistant");

            /* collect text */
            char *text_buf = NULL;
            size_t off = 0;
            cJSON *block;
            cJSON *tool_calls = NULL;
            cJSON_ArrayForEach(block, content) {
                cJSON *btype = cJSON_GetObjectItem(block, "type");
                if (btype && cJSON_IsString(btype) && strcmp(btype->valuestring, "text") == 0) {
                    cJSON *text = cJSON_GetObjectItem(block, "text");
                    if (text && cJSON_IsString(text)) {
                        size_t tlen = strlen(text->valuestring);
                        char *tmp = realloc(text_buf, off + tlen + 1);
                        if (tmp) {
                            text_buf = tmp;
                            memcpy(text_buf + off, text->valuestring, tlen);
                            off += tlen;
                            text_buf[off] = '\0';
                        }
                    }
                } else if (btype && cJSON_IsString(btype) && strcmp(btype->valuestring, "tool_use") == 0) {
                    if (!tool_calls) tool_calls = cJSON_CreateArray();
                    cJSON *id = cJSON_GetObjectItem(block, "id");
                    cJSON *name = cJSON_GetObjectItem(block, "name");
                    cJSON *input = cJSON_GetObjectItem(block, "input");
                    if (!name || !cJSON_IsString(name)) continue;

                    cJSON *tc = cJSON_CreateObject();
                    if (id && cJSON_IsString(id)) {
                        cJSON_AddStringToObject(tc, "id", id->valuestring);
                    }
                    cJSON_AddStringToObject(tc, "type", "function");
                    cJSON *func = cJSON_CreateObject();
                    cJSON_AddStringToObject(func, "name", name->valuestring);
                    if (input) {
                        char *args = cJSON_PrintUnformatted(input);
                        if (args) {
                            cJSON_AddStringToObject(func, "arguments", args);
                            free(args);
                        }
                    }
                    cJSON_AddItemToObject(tc, "function", func);
                    cJSON_AddItemToArray(tool_calls, tc);
                }
            }
            if (text_buf) {
                cJSON_AddStringToObject(m, "content", text_buf);
            } else {
                cJSON_AddStringToObject(m, "content", "");
            }
            if (tool_calls) {
                cJSON_AddItemToObject(m, "tool_calls", tool_calls);
            }
            cJSON_AddItemToArray(out, m);
            free(text_buf);
        } else if (strcmp(role->valuestring, "user") == 0) {
            /* tool_result blocks become role=tool */
            cJSON *block;
            bool has_user_text = false;
            char *text_buf = NULL;
            size_t off = 0;
            cJSON_ArrayForEach(block, content) {
                cJSON *btype = cJSON_GetObjectItem(block, "type");
                if (btype && cJSON_IsString(btype) && strcmp(btype->valuestring, "tool_result") == 0) {
                    cJSON *tool_id = cJSON_GetObjectItem(block, "tool_use_id");
                    cJSON *tcontent = cJSON_GetObjectItem(block, "content");
                    if (!tool_id || !cJSON_IsString(tool_id)) continue;
                    cJSON *tm = cJSON_CreateObject();
                    cJSON_AddStringToObject(tm, "role", "tool");
                    cJSON_AddStringToObject(tm, "tool_call_id", tool_id->valuestring);
                    if (tcontent && cJSON_IsString(tcontent)) {
                        cJSON_AddStringToObject(tm, "content", tcontent->valuestring);
                    } else {
                        cJSON_AddStringToObject(tm, "content", "");
                    }
                    cJSON_AddItemToArray(out, tm);
                } else if (btype && cJSON_IsString(btype) && strcmp(btype->valuestring, "text") == 0) {
                    cJSON *text = cJSON_GetObjectItem(block, "text");
                    if (text && cJSON_IsString(text)) {
                        size_t tlen = strlen(text->valuestring);
                        char *tmp = realloc(text_buf, off + tlen + 1);
                        if (tmp) {
                            text_buf = tmp;
                            memcpy(text_buf + off, text->valuestring, tlen);
                            off += tlen;
                            text_buf[off] = '\0';
                        }
                        has_user_text = true;
                    }
                }
            }
            if (has_user_text) {
                cJSON *um = cJSON_CreateObject();
                cJSON_AddStringToObject(um, "role", "user");
                cJSON_AddStringToObject(um, "content", text_buf);
                cJSON_AddItemToArray(out, um);
            }
            free(text_buf);
        }
    }

    return out;
}

/* ── Public: chat with tools (non-streaming) ──────────────────── */

void llm_response_free(llm_response_t *resp)
{
    free(resp->text);
    resp->text = NULL;
    resp->text_len = 0;
    for (int i = 0; i < resp->call_count; i++) {
        free(resp->calls[i].input);
        resp->calls[i].input = NULL;
    }
    resp->call_count = 0;
    resp->tool_use = false;
}

esp_err_t llm_chat_tools(const char *system_prompt,
                         cJSON *messages,
                         const char *tools_json,
                         llm_response_t *resp)
{
    esp_err_t preflight = llm_preflight_check();
    if (preflight != ESP_OK) return preflight;

    const char *candidate_models[1 + LLM_OPENROUTER_FALLBACK_COUNT] = {0};
    size_t candidate_count = llm_collect_model_candidates(candidate_models,
                                                          sizeof(candidate_models) / sizeof(candidate_models[0]));
    esp_err_t last_err = ESP_FAIL;

    for (size_t idx = 0; idx < candidate_count; idx++) {
        const char *model = candidate_models[idx];
        bool parse_failed = false;
        bool empty_response = false;
        int status = 0;

        memset(resp, 0, sizeof(*resp));

        cJSON *body = cJSON_CreateObject();
        cJSON_AddStringToObject(body, "model", model);
        if (provider_is_openai()) {
            cJSON_AddNumberToObject(body, "max_completion_tokens", MIMI_LLM_MAX_TOKENS);
        } else {
            cJSON_AddNumberToObject(body, "max_tokens", MIMI_LLM_MAX_TOKENS);
        }

        if (provider_is_openai()) {
            cJSON *openai_msgs = convert_messages_openai(system_prompt, messages);
            cJSON_AddItemToObject(body, "messages", openai_msgs);

            if (tools_json) {
                cJSON *tools = convert_tools_openai(tools_json);
                if (tools) {
                    cJSON_AddItemToObject(body, "tools", tools);
                    cJSON_AddStringToObject(body, "tool_choice", "auto");
                }
            }
        } else {
            cJSON_AddStringToObject(body, "system", system_prompt);

            cJSON *msgs_copy = cJSON_Duplicate(messages, 1);
            cJSON_AddItemToObject(body, "messages", msgs_copy);

            if (tools_json) {
                cJSON *tools = cJSON_Parse(tools_json);
                if (tools) {
                    cJSON_AddItemToObject(body, "tools", tools);
                }
            }
        }

        char *post_data = cJSON_PrintUnformatted(body);
        cJSON_Delete(body);
        if (!post_data) {
            return ESP_ERR_NO_MEM;
        }

        ESP_LOGI(TAG, "Calling LLM API with tools (provider: %s, model: %s, body: %d bytes)",
                 s_provider, model, (int)strlen(post_data));
        llm_log_payload("LLM tools request", post_data);

        resp_buf_t rb;
        if (resp_buf_init(&rb, MIMI_LLM_STREAM_BUF_SIZE) != ESP_OK) {
            free(post_data);
            return ESP_ERR_NO_MEM;
        }

        last_err = llm_http_call_with_retry(post_data, &rb, &status);
        free(post_data);

        if (last_err != ESP_OK) {
            ESP_LOGE(TAG,
                     "HTTP request failed: err=%s provider=%s host=%s proxy=%s model=%s",
                     esp_err_to_name(last_err),
                     s_provider,
                     llm_api_host(),
                     http_proxy_is_enabled() ? "on" : "off",
                     model);
            if (last_err == ESP_ERR_HTTP_CONNECT) {
                ESP_LOGE(TAG,
                         "Connect/TLS failure. If you see cert verify errors, check system time and certificate chain");
            }
            llm_log_payload("LLM tools partial response", rb.data);
        } else {
            llm_log_payload("LLM tools raw response", rb.data);
        }

        if (last_err == ESP_OK && status == 200) {
            cJSON *root = cJSON_Parse(rb.data);
            if (!root) {
                ESP_LOGE(TAG, "Failed to parse API response JSON (model=%s)", model);
                parse_failed = true;
            } else {
                if (provider_is_openai()) {
                    cJSON *choices = cJSON_GetObjectItem(root, "choices");
                    cJSON *choice0 = choices && cJSON_IsArray(choices) ? cJSON_GetArrayItem(choices, 0) : NULL;
                    if (choice0) {
                        cJSON *finish = cJSON_GetObjectItem(choice0, "finish_reason");
                        if (finish && cJSON_IsString(finish)) {
                            resp->tool_use = (strcmp(finish->valuestring, "tool_calls") == 0);
                        }

                        cJSON *message = cJSON_GetObjectItem(choice0, "message");
                        if (message) {
                            cJSON *content = cJSON_GetObjectItem(message, "content");
                            if (content && cJSON_IsString(content)) {
                                size_t tlen = strlen(content->valuestring);
                                resp->text = calloc(1, tlen + 1);
                                if (resp->text) {
                                    memcpy(resp->text, content->valuestring, tlen);
                                    resp->text_len = tlen;
                                }
                            }

                            cJSON *tool_calls = cJSON_GetObjectItem(message, "tool_calls");
                            if (tool_calls && cJSON_IsArray(tool_calls)) {
                                cJSON *tc;
                                cJSON_ArrayForEach(tc, tool_calls) {
                                    if (resp->call_count >= MIMI_MAX_TOOL_CALLS) break;
                                    llm_tool_call_t *call = &resp->calls[resp->call_count];
                                    cJSON *id = cJSON_GetObjectItem(tc, "id");
                                    cJSON *func = cJSON_GetObjectItem(tc, "function");
                                    if (id && cJSON_IsString(id)) {
                                        strncpy(call->id, id->valuestring, sizeof(call->id) - 1);
                                    }
                                    if (func) {
                                        cJSON *name = cJSON_GetObjectItem(func, "name");
                                        cJSON *args = cJSON_GetObjectItem(func, "arguments");
                                        if (name && cJSON_IsString(name)) {
                                            strncpy(call->name, name->valuestring, sizeof(call->name) - 1);
                                        }
                                        if (args && cJSON_IsString(args)) {
                                            call->input = strdup(args->valuestring);
                                            if (call->input) {
                                                call->input_len = strlen(call->input);
                                            }
                                        }
                                    }
                                    resp->call_count++;
                                }
                                if (resp->call_count > 0) {
                                    resp->tool_use = true;
                                }
                            }
                        }
                    }
                } else {
                    cJSON *stop_reason = cJSON_GetObjectItem(root, "stop_reason");
                    if (stop_reason && cJSON_IsString(stop_reason)) {
                        resp->tool_use = (strcmp(stop_reason->valuestring, "tool_use") == 0);
                    }

                    cJSON *content = cJSON_GetObjectItem(root, "content");
                    if (content && cJSON_IsArray(content)) {
                        size_t total_text = 0;
                        cJSON *block;
                        cJSON_ArrayForEach(block, content) {
                            cJSON *btype = cJSON_GetObjectItem(block, "type");
                            if (btype && strcmp(btype->valuestring, "text") == 0) {
                                cJSON *text = cJSON_GetObjectItem(block, "text");
                                if (text && cJSON_IsString(text)) {
                                    total_text += strlen(text->valuestring);
                                }
                            }
                        }

                        if (total_text > 0) {
                            resp->text = calloc(1, total_text + 1);
                            if (resp->text) {
                                cJSON_ArrayForEach(block, content) {
                                    cJSON *btype = cJSON_GetObjectItem(block, "type");
                                    if (!btype || strcmp(btype->valuestring, "text") != 0) continue;
                                    cJSON *text = cJSON_GetObjectItem(block, "text");
                                    if (!text || !cJSON_IsString(text)) continue;
                                    size_t tlen = strlen(text->valuestring);
                                    memcpy(resp->text + resp->text_len, text->valuestring, tlen);
                                    resp->text_len += tlen;
                                }
                                resp->text[resp->text_len] = '\0';
                            }
                        }

                        cJSON_ArrayForEach(block, content) {
                            cJSON *btype = cJSON_GetObjectItem(block, "type");
                            if (!btype || strcmp(btype->valuestring, "tool_use") != 0) continue;
                            if (resp->call_count >= MIMI_MAX_TOOL_CALLS) break;

                            llm_tool_call_t *call = &resp->calls[resp->call_count];

                            cJSON *id = cJSON_GetObjectItem(block, "id");
                            if (id && cJSON_IsString(id)) {
                                strncpy(call->id, id->valuestring, sizeof(call->id) - 1);
                            }

                            cJSON *name = cJSON_GetObjectItem(block, "name");
                            if (name && cJSON_IsString(name)) {
                                strncpy(call->name, name->valuestring, sizeof(call->name) - 1);
                            }

                            cJSON *input = cJSON_GetObjectItem(block, "input");
                            if (input) {
                                char *input_str = cJSON_PrintUnformatted(input);
                                if (input_str) {
                                    call->input = input_str;
                                    call->input_len = strlen(input_str);
                                }
                            }

                            resp->call_count++;
                        }
                    }
                }

                cJSON_Delete(root);
            }
        } else if (last_err == ESP_OK && status != 200) {
            ESP_LOGE(TAG, "API error %d: %.500s", status, rb.data ? rb.data : "");
        }

        resp_buf_free(&rb);

        empty_response = (resp->text_len == 0 && resp->call_count == 0);
        llm_attempt_outcome_t outcome = llm_classify_attempt_result(last_err,
                                                                    status,
                                                                    parse_failed,
                                                                    empty_response);
        if (outcome == LLM_ATTEMPT_OUTCOME_SUCCESS) {
            ESP_LOGI(TAG, "Response: %d bytes text, %d tool calls, stop=%s",
                     (int)resp->text_len, resp->call_count,
                     resp->tool_use ? "tool_use" : "end_turn");
            if (idx > 0) {
                ESP_LOGW(TAG, "OpenRouter fallback succeeded with model: %s", model);
            }
            return ESP_OK;
        }

        if (last_err == ESP_OK) {
            last_err = ESP_FAIL;
        }

        llm_response_free(resp);

        if (outcome == LLM_ATTEMPT_OUTCOME_FAIL || idx + 1 >= candidate_count) {
            break;
        }

        ESP_LOGW(TAG, "OpenRouter fallback: model %s unavailable, trying %s",
                 model, candidate_models[idx + 1]);
    }

    memset(resp, 0, sizeof(*resp));
    return last_err;
}

/* ── NVS helpers ──────────────────────────────────────────────── */

esp_err_t llm_set_api_key(const char *api_key)
{
    nvs_handle_t nvs;
    ESP_ERROR_CHECK(nvs_open(MIMI_NVS_LLM, NVS_READWRITE, &nvs));
    ESP_ERROR_CHECK(nvs_set_str(nvs, MIMI_NVS_KEY_API_KEY, api_key));
    ESP_ERROR_CHECK(nvs_commit(nvs));
    nvs_close(nvs);

    safe_copy(s_api_key, sizeof(s_api_key), api_key);
    ESP_LOGI(TAG, "API key saved");
    return ESP_OK;
}

esp_err_t llm_set_model(const char *model)
{
    nvs_handle_t nvs;
    ESP_ERROR_CHECK(nvs_open(MIMI_NVS_LLM, NVS_READWRITE, &nvs));
    ESP_ERROR_CHECK(nvs_set_str(nvs, MIMI_NVS_KEY_MODEL, model));
    ESP_ERROR_CHECK(nvs_commit(nvs));
    nvs_close(nvs);

    safe_copy(s_model, sizeof(s_model), model);
    ESP_LOGI(TAG, "Model set to: %s", s_model);
    return ESP_OK;
}

esp_err_t llm_set_provider(const char *provider)
{
    nvs_handle_t nvs;
    ESP_ERROR_CHECK(nvs_open(MIMI_NVS_LLM, NVS_READWRITE, &nvs));
    ESP_ERROR_CHECK(nvs_set_str(nvs, MIMI_NVS_KEY_PROVIDER, provider));
    ESP_ERROR_CHECK(nvs_commit(nvs));
    nvs_close(nvs);

    safe_copy(s_provider, sizeof(s_provider), provider);
    ESP_LOGI(TAG, "Provider set to: %s", s_provider);
    return ESP_OK;
}

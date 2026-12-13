#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#define WIFI_SSID "Neko_AP"
#define WIFI_PASSWORD "12345678"
#define UDP_PORT 3333
#if RX_ROLE != 1 && RX_ROLE != 2
#error "RX_ROLE must be 1 or 2"
#endif
#define RX_HOST (RX_ROLE + 1)

static const char *TAG = "CSI_RX";
static const uint8_t ap_mac[] = {0x02, 0x48, 0x41, 0x52, 0x00, 0x01};
static uint8_t receiver_mac[6];

#define LLTF_BYTES 128

typedef struct {
    uint64_t timestamp_us;
    uint32_t sequence;
    uint32_t dropped;
    int8_t rssi;
    uint8_t channel;
    bool first_word_invalid;
    uint8_t raw[LLTF_BYTES];
} sample_t;

static QueueHandle_t queue;
static uint32_t boot_id;

static void capture(void *ctx, wifi_csi_info_t *info)
{
    static uint32_t sequence, dropped;
    // HT20 without STBC gives 128 bytes of LLTF followed by 128 bytes of HT-LTF.
    if (!info || !info->buf || info->len != 2 * LLTF_BYTES ||
        info->rx_ctrl.sig_mode != 1 || info->rx_ctrl.cwb ||
        info->rx_ctrl.secondary_channel || info->rx_ctrl.stbc ||
        memcmp(info->mac, ap_mac, sizeof(ap_mac)) ||
        memcmp(info->dmac, receiver_mac, sizeof(receiver_mac))) {
        return;
    }
    sample_t sample = {
        .timestamp_us = esp_timer_get_time(),
        .sequence = sequence++,
        .dropped = dropped,
        .rssi = info->rx_ctrl.rssi,
        .channel = info->rx_ctrl.channel,
        .first_word_invalid = info->first_word_invalid,
    };
    memcpy(sample.raw, info->buf, sizeof(sample.raw));
    if (xQueueSend(queue, &sample, 0) != pdTRUE) {
        dropped++;
    }
}

static void write_serial(void *ctx)
{
    static const char hex[] = "0123456789abcdef";
    sample_t sample;
    char line[390];
    while (true) {
        if (xQueueReceive(queue, &sample, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        int length = snprintf(line, sizeof(line),
            "CSI1,%d,%" PRIu32 ",%" PRIu32 ",%" PRIu64 ",%d,%u,%u,%" PRIu32 ",",
            RX_ROLE, boot_id, sample.sequence, sample.timestamp_us,
            (int)sample.rssi, (unsigned)sample.channel, (unsigned)sample.first_word_invalid,
            sample.dropped);
        for (size_t i = 0; i < sizeof(sample.raw); i++) {
            line[length++] = hex[sample.raw[i] >> 4];
            line[length++] = hex[sample.raw[i] & 15];
        }
        line[length++] = '\n';
        fwrite(line, 1, length, stdout);
        fflush(stdout);
    }
}

static void start_csi(void)
{
    boot_id = esp_random();
    queue = xQueueCreate(32, sizeof(sample_t));
    ESP_ERROR_CHECK(queue ? ESP_OK : ESP_ERR_NO_MEM);
    BaseType_t task = xTaskCreate(write_serial, "csi_serial", 4096, NULL, 4, NULL);
    ESP_ERROR_CHECK(task == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);

    wifi_csi_config_t config = {
        .lltf_en = true,
        .htltf_en = true,
        .channel_filter_en = true,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(capture, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}
static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting");
        ESP_ERROR_CHECK_WITHOUT_ABORT(esp_wifi_connect());
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        const ip_event_got_ip_t *event = data;
        ESP_LOGI(TAG, "RX%d connected at " IPSTR, RX_ROLE, IP2STR(&event->ip_info.ip));
    }
}

static void receive_udp(void)
{
    const int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        ESP_LOGE(TAG, "UDP socket failed: errno=%d", errno);
        return;
    }
    const struct sockaddr_in address = {
        .sin_family = AF_INET,
        .sin_port = htons(UDP_PORT),
        .sin_addr.s_addr = htonl(INADDR_ANY),
    };
    if (bind(sock, (const struct sockaddr *)&address, sizeof(address)) < 0) {
        ESP_LOGE(TAG, "UDP bind failed: errno=%d", errno);
        close(sock);
        return;
    }

    ESP_ERROR_CHECK(esp_wifi_connect());
    char payload[256];
    bool received = false;
    for (;;) {
        if (recvfrom(sock, payload, sizeof(payload), 0, NULL, NULL) < 0) {
            ESP_LOGE(TAG, "UDP receive failed: errno=%d", errno);
            close(sock);
            return;
        }
        if (!received) {
            ESP_LOGI(TAG, "Receiving UDP on port %d", UDP_PORT);
            received = true;
        }
    }
}

void app_main(void)
{
    esp_err_t error = nvs_flash_init();
    if (error == ESP_ERR_NVS_NO_FREE_PAGES || error == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        error = nvs_flash_init();
    }
    ESP_ERROR_CHECK(error);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_t *sta = esp_netif_create_default_wifi_sta();
    ESP_ERROR_CHECK(esp_netif_dhcpc_stop(sta));
    const esp_netif_ip_info_t address = {
        .ip.addr = ESP_IP4TOADDR(192, 168, 4, RX_HOST),
        .gw.addr = ESP_IP4TOADDR(192, 168, 4, 1),
        .netmask.addr = ESP_IP4TOADDR(255, 255, 255, 0),
    };
    ESP_ERROR_CHECK(esp_netif_set_ip_info(sta, &address));

    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    wifi_config_t wifi = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASSWORD,
            .bssid_set = true,
            .threshold.authmode = WIFI_AUTH_WPA2_PSK,
        },
    };
    memcpy(wifi.sta.bssid, ap_mac, sizeof(ap_mac));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW20));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED,
                                              wifi_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                              wifi_event, NULL));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_get_mac(WIFI_IF_STA, receiver_mac));
    start_csi();
    receive_udp();
}

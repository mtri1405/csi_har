#include "csi_receiver.h"

#include <string.h>

#include "esp_err.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"
#include "sdkconfig.h"

#define LLTF_BYTES 128
#define CSI_HEADER_BYTES 28

typedef struct {
    uint64_t timestamp_us;
    uint32_t sequence;
    int8_t rssi;
    uint8_t first_word_invalid;
    uint8_t channel;
    int8_t lltf[LLTF_BYTES];
} csi_sample_t;

static QueueHandle_t samples;
static uint32_t boot_id;
static uint8_t router_mac[6];
static uint8_t station_mac[6];
static bool link_active;
static portMUX_TYPE link_lock = portMUX_INITIALIZER_UNLOCKED;
static struct sockaddr_in laptop;

void csi_set_link(const uint8_t *bssid, const uint8_t *sta_mac)
{
    portENTER_CRITICAL(&link_lock);
    link_active = bssid != NULL;
    if (link_active) {
        memcpy(router_mac, bssid, sizeof(router_mac));
        memcpy(station_mac, sta_mac, sizeof(station_mac));
    }
    portEXIT_CRITICAL(&link_lock);
    if (!bssid && samples) {
        xQueueReset(samples);
    }
}

static void capture(void *ctx, wifi_csi_info_t *info)
{
    const uint64_t timestamp_us = esp_timer_get_time();
    static uint32_t sequence;
    if (!info || !info->buf || info->len != LLTF_BYTES || info->rx_ctrl.cwb != 0) {
        return;
    }

    portENTER_CRITICAL(&link_lock);
    bool matched = link_active && memcmp(info->mac, router_mac, 6) == 0 &&
                   memcmp(info->dmac, station_mac, 6) == 0;
    portEXIT_CRITICAL(&link_lock);
    if (!matched) {
        return;
    }

    csi_sample_t sample = {
        .timestamp_us = timestamp_us,
        .sequence = sequence++,
        .rssi = info->rx_ctrl.rssi,
        .first_word_invalid = info->first_word_invalid,
        .channel = info->rx_ctrl.channel,
    };
    memcpy(sample.lltf, info->buf, LLTF_BYTES);
    xQueueSend(samples, &sample, 0);
}

static void write_u32(uint8_t *dest, uint32_t value)
{
    value = htonl(value);
    memcpy(dest, &value, sizeof(value));
}

static void write_u64(uint8_t *dest, uint64_t value)
{
    write_u32(dest, value >> 32);
    write_u32(dest + 4, (uint32_t)value);
}

static void reply_to_sync(int fd)
{
    uint8_t request[9];
    struct sockaddr_in peer;
    socklen_t peer_size = sizeof(peer);
    int length = recvfrom(fd, request, sizeof(request), MSG_DONTWAIT,
                          (struct sockaddr *)&peer, &peer_size);
    uint64_t received_us = esp_timer_get_time();
    if (length != 8 || memcmp(request, "HSQ1", 4) != 0 ||
        peer.sin_addr.s_addr != laptop.sin_addr.s_addr || peer.sin_port != laptop.sin_port) {
        return;
    }

    uint8_t reply[32] = {'H', 'S', 'R', '1'};
    write_u32(reply + 4, CONFIG_CSI_NODE_ID);
    write_u32(reply + 8, boot_id);
    memcpy(reply + 12, request + 4, 4);
    write_u64(reply + 16, received_us);
    write_u64(reply + 24, esp_timer_get_time());
    sendto(fd, reply, sizeof(reply), MSG_DONTWAIT, (struct sockaddr *)&laptop, sizeof(laptop));
}

static void udp_task(void *arg)
{
    int fd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (fd < 0) {
        ESP_LOGE("CSI", "Cannot create UDP socket");
        vTaskDelete(NULL);
        return;
    }

    csi_sample_t sample;
    uint8_t packet[CSI_HEADER_BYTES + LLTF_BYTES] = {'H', 'C', 'S', '1'};
    write_u32(packet + 4, CONFIG_CSI_NODE_ID);
    write_u32(packet + 8, boot_id);
    for (;;) {
        if (xQueueReceive(samples, &sample, pdMS_TO_TICKS(10)) == pdTRUE) {
            write_u32(packet + 12, sample.sequence);
            write_u64(packet + 16, sample.timestamp_us);
            packet[24] = (uint8_t)sample.rssi;
            packet[25] = sample.first_word_invalid;
            packet[26] = sample.channel;
            packet[27] = 0;
            memcpy(packet + CSI_HEADER_BYTES, sample.lltf, LLTF_BYTES);
            sendto(fd, packet, sizeof(packet), MSG_DONTWAIT,
                   (struct sockaddr *)&laptop, sizeof(laptop));
        }
        reply_to_sync(fd);
    }
}

void csi_init(void)
{
    laptop.sin_family = AF_INET;
    laptop.sin_port = htons(CONFIG_CSI_UDP_PORT);
    ESP_ERROR_CHECK(inet_pton(AF_INET, CONFIG_CSI_LAPTOP_IPV4, &laptop.sin_addr) == 1 &&
                    laptop.sin_addr.s_addr != INADDR_ANY &&
                    laptop.sin_addr.s_addr != INADDR_BROADCAST ? ESP_OK : ESP_ERR_INVALID_ARG);
    boot_id = esp_random();
    samples = xQueueCreate(64, sizeof(csi_sample_t));
    ESP_ERROR_CHECK(samples ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(xTaskCreate(udp_task, "csi_udp", 4096, NULL, 3, NULL) == pdPASS
                    ? ESP_OK : ESP_ERR_NO_MEM);
    wifi_csi_config_t config = {
        .lltf_en = true,
        .htltf_en = false,
        .stbc_htltf2_en = false,
        .ltf_merge_en = false,
        .channel_filter_en = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(capture, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

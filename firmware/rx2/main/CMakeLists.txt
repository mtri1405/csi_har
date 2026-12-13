idf_component_register(SRCS "../../receiver/receiver.c"
                       PRIV_REQUIRES esp_wifi esp_event esp_netif nvs_flash lwip esp_timer esp_hw_support)

target_compile_definitions(${COMPONENT_LIB} PRIVATE RX_ROLE=2)

"""碧藍航線繁中服（台服新版 UI）實機校準 1280x720 邏輯座標、ROI 區域與 OCR 關鍵字字典."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 全部經雷電模擬器實機截圖校準的 1280x720 標準邏輯座標
# 所有互動均優先「範本比對 -> OCR 文字定位」，下列座標作為精準後備點位
# ---------------------------------------------------------------------------
POS = {
    # 通用導航按鈕
    "top_back": (58, 48),           # 左上角返回鍵
    "top_home": (1234, 34),         # 右上角回主頁（房子圖示；注意後宅此處是「目前樓層 1F」，嚴禁點擊！）
    "dorm_back": (62, 50),          # 後宅左上角黃色 < 返回鍵
    "room_blank": (220, 220),       # 3D 角色互動房左上安全牆面（推進對話且避開中央角色）
    "living_dismiss": (50, 360),    # 生活區彈窗左側安全邊緣（關閉彈窗且避開右側「宿舍計劃」）
    "safe_blank": (640, 685),       # 下方安全空白處（關閉獲得道具/點擊繼續）
    "center": (640, 360),           # 畫面正中央
    "popup_close_x": (1203, 93),    # 新版 UI 活動/系統公告彈窗右上角關閉 X
    "popup_outer_margin": (640, 22),# 彈窗外暗色遮罩區（備用關閉點）

    # 主頁（母港）實測座標
    "main_battle": (1190, 515),     # 右下大藍色「出擊」按鈕
    "main_formation": (1078, 473),  # 編隊
    "main_mail": (1051, 36),        # 右上信封「郵件」圖示（注意 1136 是公告、1222 是設定）
    "main_shop": (125, 677),        # 底部商店
    "main_dock": (281, 677),        # 底部船塢
    "main_depot": (438, 678),       # 底部倉庫
    "main_living": (583, 678),      # 底部生活區
    "main_lab": (751, 677),         # 底部科研（軍部科研室）
    "main_missions": (910, 677),    # 底部任務
    "main_build": (1064, 677),      # 底部建造（內含退役頁籤）
    "main_guild": (1212, 677),      # 底部大艦隊
    "main_shortcut_tab": (22, 224), # 左側快捷通知抽屜（> 圖示）
    "shortcut_canteen": (115, 155), # 快捷抽屜「海軍食堂」（石油）
    "shortcut_merchant": (285, 155),# 快捷抽屜「合作社」（物資）
    "shortcut_lecture": (455, 155), # 快捷抽屜「大講堂」（艦艇演習數據/經驗書）
    "shortcut_dismiss": (920, 360), # 快捷抽屜右側安全關閉區（避開 x=600 的巡遊/META）

    # 船塢篩選與建造退役實測座標
    "dock_filter_btn": (1127, 30),  # 船塢右上「篩選」按鈕
    "dock_filter_none": (288, 520), # 篩選彈窗「附加索引 -> 無限制」
    "dock_filter_enh": (731, 519),  # 篩選彈窗「附加索引 -> 可強化」
    "dock_filter_ok": (800, 670),   # 篩選彈窗「確定」
    "build_retire_tab": (50, 496),  # 建造介面左側「退役」頁籤

    # 出擊入口頁實測座標
    "battle_main": (340, 360),      # 主線章節
    "battle_opsi": (730, 445),      # 大型作戰（大世界）
    "battle_daily": (720, 612),     # 每日任務（每日副本）
    "battle_commission": (880, 612),# 委託任務
    "battle_pvp": (1035, 612),      # 演習入口

    # 生活區 & 學院實測座標
    "living_academy": (230, 470),   # 生活區 -> 學院
    "living_dorm": (435, 470),      # 生活區 -> 後宅
    "academy_tactical": (760, 175), # 學院 -> 戰術學院（實測 20261221_1839 截圖）

    # 科研 & 軍部科研室實測座標
    "lab_research_room": (394, 462),# 科研 -> 軍部科研室
    "research_queue_btn": (35, 360),# 軍部科研室左側垂直「隊列詳情」頁籤
    "research_refresh_btn": (1229, 670), # 軍部科研室右下「點擊刷新」

    # 商店 & 軍火補給商店實測座標
    "shop_supply_store": (1065, 600),# 商店右下「補給商店」入口（進入軍火）
    "shop_munitions_tab": (280, 108),# 補給商店頂部「軍火」頁籤

    # 大艦隊側邊欄實測座標
    "guild_logistics_tab": (50, 464),# 大艦隊左側「後勤」
    "guild_operation_tab": (51, 654),# 大艦隊左側「作戰」

    # 每日挑戰內頁 & 主線章節地圖頁（實測 1280x720）
    "daily_quick_battle": (1060, 610),
    "daily_carousel_left": (46, 388),  # 每日副本橫向輪播左箭頭 <
    "daily_carousel_right": (1203, 388),# 每日副本橫向輪播右箭頭 >
    "daily_top_difficulty": (494, 255),# 每日副本內頁最高難度條目（如 Lv.95 商船護送）
    "campaign_prev_chap": (59, 390),   # 主線左上/左箭頭「上一章」
    "campaign_next_chap": (1237, 390), # 主線右箭頭「下一章」
    "campaign_mode_toggle": (115, 665),# 主線左下「困難/普通」模式切換鈕
    "sortie_max_btn": (919, 294),      # 連續作戰彈窗「MAX」按鈕

    # 後宅常用點位（實測 20261221_0844 影片校準 1280x720）
    "dorm_feed_btn": (255, 655),    # 後宅左下角「食量」按鈕
    "dorm_curry_slot": (813, 445),  # 海軍咖哩（食物5000）圖示中央，避開右上角 + 補買鈕
    "dorm_collect_1": (360, 290),
    "dorm_collect_2": (640, 310),
    "dorm_collect_3": (900, 290),

    # META 常用點位（實測 1280x720）
    "main_chat_bar": (1050, 622),   # 母港右下世界頻道跑馬燈（開啟聊天抽屜）
    "chat_beacon_tab": (1084, 72),  # 聊天抽屜頂部「信標」分頁
    "meta_assist_tab": (281, 55),   # 信標列表頂部「世界」分頁
    "meta_start_challenge": (1104, 659), # 信標列表右下「開始挑戰」
    "meta_refresh_btn": (615, 55),  # 信標列表頂部刷新圓箭頭

    # 大型作戰（大世界）實測座標
    "opsi_ap_bar": (928, 36),       # 頂部行動力條（MAX:200 下方）
    "opsi_storage": (669, 659),     # 底部「儲物艙」
    "opsi_info": (802, 659),        # 底部「情報」
    "opsi_overview": (1028, 659),   # 底部「作戰總覽」
    "opsi_enter_port": (1221, 665), # 右下「進入港口」
    "opsi_auto_search": (1232, 538),# 右側「自律尋敵」
    "opsi_strategic": (1229, 595),  # 右側「計劃作戰」（官方連續自律清圖/安全海域重複刷）
    "opsi_order": (1250, 270),      # 右側「FLEET」艦隊指令
    "opsi_exit": (58, 48),          # 左上返回主頁
    "opsi_map_center": (640, 360),
}

# ---------------------------------------------------------------------------
# 常用區域 ROI（x1, y1, x2, y2）
# ---------------------------------------------------------------------------
ROI_REGIONS = {
    "full": (0, 0, 1280, 720),
    "top_bar": (0, 0, 1280, 90),
    # 嚴格限定底部導航列（避開 y=621 的世界頻道跑馬燈）
    "bottom_bar": (0, 645, 1280, 720),
    "right_panel": (850, 100, 1280, 700),
    "center_dialog": (240, 140, 1040, 600),
    "dialog_buttons": (280, 460, 1000, 620),
    "main_battle_area": (1100, 420, 1275, 605),
    # 生活區彈窗僅涵蓋左側「學院 / 後宅」安全區域，嚴禁點擊右側 x>=960 的「養成計劃 / 宿舍計劃」
    "living_safe_cards": (100, 320, 620, 620),
    "main_mail_red_dot": (1020, 12, 1088, 60),
    "main_mission_red_dot": (860, 640, 965, 715),
    "main_guild_red_dot": (1160, 640, 1275, 715),
    "opsi_ap_roi": (860, 12, 980, 56),
    "opsi_bottom_right": (1120, 450, 1280, 710),
    "opsi_bottom_menu": (500, 620, 1275, 715),
    "opsi_right_menu": (1120, 220, 1280, 630),
    "opsi_zone_title": (100, 10, 520, 70),
}

# ---------------------------------------------------------------------------
# 繁中服介面關鍵字字典（經實機 OCR 校對，並支援 text_norm 繁簡統一）
# ---------------------------------------------------------------------------
KW = {
    # 主頁辨識特徵
    "main_page_markers": ("出擊", "建造", "編隊", "船塢", "大艦隊", "生活區", "任務", "科研"),
    "main_bottom_markers": ("商店", "船塢", "倉庫", "生活區", "科研", "任務", "建造", "大艦隊"),
    "battle_menu_markers": ("主線", "大型作戰", "每日任務", "委託任務", "演習", "作戰檔案", "WEIGH ANCHOR"),
    "battle_entry": ("出擊",),
    "daily_raid_entry": ("每日任務", "每日挑戰", "每日"),
    "opsi_entry": ("大型作戰", "OPERATION"),

    # 登入與公告
    "login_enter": ("點擊螢幕", "進入遊戲", "開始遊戲", "點擊開始"),
    "announcement": ("活動公告", "系統公告", "遊戲公告", "ANNOUNCEMENTS"),
    "battle_pause_dialog": ("繼續戰鬥", "退出戰鬥"),
    "in_battle_hud": ("停止自律", "自律戰鬥"),
    "daily_checkin": ("每月簽到", "每日簽到", "簽到"),
    # 活動總覽頁（左側分頁含「每月簽到」，不是彈窗，不能用點空白關閉）
    "event_list_page": ("活動總覽", "EVENT LIST"),

    # 通用確認與關閉
    "confirm": ("確定", "確認", "好的"),
    # 純機率/獎勵說明視窗（不含確定/購買按鈕）
    "info_probability_popup": ("有機率額外獲得", "必定可獲得以下道具", "所有機率單獨計算"),
    "cancel": ("取消", "放棄"),
    "continue_tap": ("點擊繼續", "點擊空白", "獲得道具", "獲得獎勵", "點擊螢幕繼續"),
    "go_again": ("再次前往", "再次出擊", "繼續作戰"),
    "start_battle": ("出擊", "立刻前往", "前往", "開始作戰"),
    "reconnect": ("重新連接", "網路異常", "連接中斷", "連線中斷", "重連", "重試"),

    # 保護與警告
    "dock_full": ("船塢已滿", "船位不足", "船塢空間不足", "整理船塢", "船塢上限", "擴充船塢"),
    "oil_empty": ("石油不足", "燃料不足"),
    "ap_empty": ("行動力不足", "體力不足", "是否使用行動力"),

    # 每日副本名稱（繁中服）
    "raid_tactical_training": ("戰術研修",),
    "raid_escort_mission": ("商船護送",),
    "raid_maritime_attack": ("海域突進",),
    "raid_fierce_assault": ("斬首行動", "斬首行勤"),
    "raid_supply_line": ("破交作戰",),
    "quick_battle_multi": ("快速挑戰4次", "快速挑戰3次", "快速挑戰2次"),
    "quick_battle": ("快速挑戰", "QUICK BATTLE", "快速作戰", "一鍵掃蕩", "掃蕩"),
    "raid_remaining_zero": ("0/4", "0/3", "0/2", "0/1", "今日次數已用完", "剩餘次數0"),

    # 每日例行
    "commission_tab": ("委託任務", "委託"),
    "commission_done": ("已完成", "領取", "完成"),
    "commission_recommend": ("推薦", "一鍵推薦", "ADVICE"),
    "commission_last_fleet": ("使用上次陣容", "上次陣容", "上次隊伍", "上次編隊"),
    "commission_start": ("開始", "開始委託", "出發", "START"),
    "commission_urgent": ("緊急委託", "限時委託", "限時"),
    "commission_daily": ("每日", "日常委託", "日常"),
    "commission_furniture": ("家具幣", "傢俱幣", "家具"),
    "commission_oil": ("石油", "燃料", "OIL"),

    "living_area": ("生活區",),
    "shortcut_academy_items": ("海軍食堂", "合作社", "大講堂", "CANTEEN", "LECTURE HALL"),
    # 注意：不可放「指揮喵」— 學院地圖左側建築也叫「指揮喵」，會誤判為生活區彈窗而卡死！
    "living_overlay_markers": ("養成計劃", "宿舍計劃", "島嶼計劃"),
    "academy_page_markers": ("ACADEMY", "戰術學院", "大講堂", "海軍食堂", "合作社", "收藏室", "遊戲屋"),
    "interactive_room_markers": ("隱藏",),
    "living_academy": ("學院", "ACADEMY"),
    "tactical_class": ("戰術學院", "技能書"),
    "tactical_continue": ("繼續學習", "繼續訓練", "是否繼續學習該技能", "是否繼續學習"),
    "tactical_start": ("開始課程", "開始學習", "開始訓練"),
    "tactical_bonus": ("EXP200%", "EXP150%", "200%", "150%", "加成", "+50%", "EXP+50%"),
    "tactical_rainbow_book": ("T4", "彩色", "彩"),
    "tactical_gold_book": ("T3", "金"),
    "tactical_purple_book": ("T2", "紫"),
    "tactical_blue_book": ("T1", "藍"),

    "dorm_entry": ("後宅", "DORM"),
    "dorm_markers": ("目前樓層", "舒適度", "食量"),
    "dorm_food": ("食量", "食物", "存糧", "補給"),
    "dorm_collect": ("領取", "收取"),

    "guild_entry": ("大艦隊",),
    "guild_logistics": ("後勤", "補給", "物資"),
    "guild_operation": ("作戰", "大艦隊作戰", "派遣", "支援"),
    "guild_claim": ("領取", "一鍵領取", "捐獻", "提交"),

    "mission_entry": ("任務",),
    "claim_all": ("一鍵領取", "全部領取", "領取全部", "領取"),
    "mail_entry": ("郵件",),

    # 軍部科研室（科研）
    "research_entry": ("科研", "研發", "ACADEMY"),
    "research_lab": ("軍部科研室", "軍部研究室", "科研項目"),
    "research_room_markers": ("軍部科研室", "研發選項", "點擊刷新", "定向研發", "魔方解析", "資金募集", "研究委託"),
    "research_start": ("確認研發", "開始研究", "開始研發", "啟動"),
    "research_queue_add": ("加入隊列",),
    "research_queue_full": ("隊列已滿", "無法加入隊列"),
    "research_queue_title": ("隊列詳情",),
    "research_refresh": ("點擊刷新", "刷新", "免費刷新"),
    "research_free": ("免費", "研究委託", "基礎研究", "數據收集", "無消耗"),

    # 每日困難關卡
    "hard_mode_toggle": ("困難", "HARD"),
    "normal_mode_toggle": ("普通", "NORMAL"),
    "stage_go": ("立刻前往", "前往", "出擊"),
    "clearing_mode": ("周回模式", "自律尋敵"),

    # 演習（PVP）
    "pvp_entry": ("演習",),
    "pvp_refresh": ("更換對手", "刷新對手", "更換"),
    "pvp_start": ("開始演習", "出擊", "挑戰"),

    # 世界頻道 / META 支援
    "meta_entry": ("信標·META", "餘燼信標", "信標", "META"),
    "meta_assist_list": ("信標列表", "BEACON LIST", "世界", "支援"),
    "meta_refresh": ("刷新", "更新"),
    "meta_fight": ("開始挑戰", "支援作戰", "BATTLE START", "出擊", "挑戰"),

    # 普通補給商店（軍火）
    "shop_entry": ("商店", "補給", "補給商店"),
    "event_shop_tab": ("補給商店", "軍火", "SUPPLY STORE"),
    "supply_shop_markers": ("補給商店", "補給道具", "軍火", "月度商店", "明石精選", "換裝商店", "已售罄"),
    "shop_exchange": ("購買", "兌換", "確認購買"),

    # 船塢整理（可強化篩選 + 安全退役）
    "dock_entry": ("船塢",),
    "build_entry": ("建造",),
    "dock_filter": ("篩選", "FILTER", "篩選欄", "排序"),
    "dock_can_enhance": ("可強化",),
    "dock_enhance_tab": ("強化",),
    "dock_enhance_fill": ("推薦", "ADVICE", "一鍵填入", "一鍵選擇", "自動填入"),
    "dock_enhance_confirm": ("強化", "ENHANCE", "確定強化"),
    "dock_enhance_maxed": ("已達上限", "強化上限", "屬性已滿", "無法繼續強化", "無可強化"),
    "dock_no_material": ("沒有可用", "無可用", "材料不足", "艦船不足", "沒有可選"),
    "retire_tab": ("退役",),
    "retire_quick": ("一鍵退役",),
    "retire_confirm": ("退役", "確定", "確認"),
    "retire_warn_high_rarity": ("超稀有", "精銳", "海上傳奇", "已突破", "高等級"),

    # 大型作戰（大世界）
    "opsi_overview": ("作戰總覽", "總覽", "OVERVIEW", "地圖總覽", "海域總覽"),
    "opsi_storage": ("儲物艙", "儲物倉", "CARGO BAY"),
    "opsi_info": ("情報", "DETAILS", "任務"),
    "opsi_auto_search": ("自律尋敵", "自律"),
    "opsi_strategic": ("計劃作戰", "計畫作戰"),
    "opsi_auto_stop": ("取消自律", "自律中", "自律尋敵中", "計劃作戰中", "計畫作戰中", "中止作戰"),
    "opsi_tuning_item": ("適性", "樣本", "資訊記錄儀", "信息記錄儀", "效能樣本"),
    "opsi_order": ("FLEET", "艦隊指令", "指令"),
    "opsi_repair": ("艦隊休整", "休整", "維修"),
    "opsi_enter_zone": ("進入海域", "前往海域", "移動", "進入"),
    "opsi_leave_zone": ("離開海域", "退出海域"),
    "opsi_enter_port": ("進入港口",),
    "opsi_port": ("紐約港", "利物浦", "直布羅陀", "聖彼得堡", "港口", "港口補給", "港口商店"),
    "opsi_port_shop": ("港口補給", "補給商店", "商店"),
    "opsi_port_mission": ("港口任務", "每日任務", "接取", "提交"),
    "opsi_obscure": ("隱秘海域", "塞壬座標記錄儀", "座標記錄儀"),
    "opsi_abyssal": ("深淵海域", "塞壬深淵", "深淵座標"),
    "opsi_stronghold": ("塞壬要塞", "大型要塞"),
    "opsi_safe_zone": ("安全海域", "侵蝕"),
    "opsi_use_item": ("使用", "開啟", "解析", "確認使用"),
    "opsi_ap_box": ("行動力儲備箱", "行動力箱", "行動力補充", "使用行動力"),
    "opsi_buy": ("購買", "兌換"),
}

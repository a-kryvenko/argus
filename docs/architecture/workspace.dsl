workspace "Argus Sunwatch" "Runtime boundaries and service ownership" {
    model {
        user = person "User" "Explores space weather and forecasts"
        client = softwareSystem "External API client" "Consumes public contracts"
        providers = softwareSystem "Observation providers" "SWPC, OMNI, JSOC, GONG and other sources"
        messaging = softwareSystem "Message delivery" "Resend and browser push services"
        argus = softwareSystem "Argus Sunwatch" "Collects observations, publishes forecasts and assesses impacts" {
            web = container "Web" "Observation and forecast UI" "Next.js"
            api = container "Public API" "Public contracts, authentication and usage statistics" "Python / HTTP"
            dashboardWorker = container "Dashboard worker" "Space weather notifications by email and push" "Python"
            clioHttp = container "Clio HTTP" "Stored observations and checksum-verified original files" "Python / HTTP"
            ouroboros = container "Ouroboros" "Live collection from Clio scouts" "Python"
            clioWorker = container "Clio worker" "Backfill, normalization and cleanup" "Python"
            prophetHttp = container "Prophet HTTP" "Stored releases, status and verification summaries" "Python / HTTP"
            prophetCron = container "Prophet cron jobs" "Input snapshots, product calculations, publication and verification" "cron / Python CLI"
            intelligenceHttp = container "Intelligence HTTP" "Spacecraft, density advisories and journal using intelligence-core" "Python / HTTP"
            intelligenceWorker = container "Intelligence worker" "Scheduled density advisories and release integration" "cron / Python CLI"
            apiDb = container "API database" "Sessions, usage statistics and notifications" "PostgreSQL / argus_api" "Database"
            clioDb = container "Clio database" "Raw and hourly observations, raw snapshots and file registry" "PostgreSQL / clio" "Database"
            prophetDb = container "Prophet database" "Snapshots, forecasts, releases and verification records" "PostgreSQL / prophet" "Database"
            intelligenceDb = container "Intelligence database" "Spacecraft, assessments, retained forecast inputs and events" "PostgreSQL / intelligence" "Database"
            archive = container "Original file archive" "AIA, HMI, GONG and DONKI originals; owned by Clio" "S3" "Storage"
            models = container "Model artifacts" "Configured inference bundles; deployed explicitly" "Files" "Storage"
            metrics = container "Historical model metrics" "Static evaluation outputs; separate from operational verification" "Files" "Storage"
        }
        user -> web "Explores observations and forecasts" "HTTPS"
        client -> api "Reads public contracts" "HTTPS"
        web -> api "Reads observations, forecasts and assessments" "HTTP"
        api -> clioHttp "Reads observations" "HTTP"
        api -> prophetHttp "Reads forecasts and verification summaries" "HTTP"
        api -> intelligenceHttp "Reads spacecraft and advisories; requests assessment" "HTTP"
        api -> apiDb "Reads and writes sessions and usage" "SQL"
        api -> metrics "Reads historical evaluation metrics"
        api -> messaging "Sends account emails" "SMTP"
        dashboardWorker -> clioHttp "Reads observations" "HTTP"
        dashboardWorker -> prophetHttp "Reads forecasts" "HTTP"
        dashboardWorker -> apiDb "Reads choices; stores events and deliveries" "SQL"
        dashboardWorker -> messaging "Sends notifications" "SMTP / Web Push"
        ouroboros -> providers "Polls live sources" "HTTP"
        ouroboros -> clioDb "Writes raw observations and snapshots" "SQL"
        ouroboros -> archive "Writes snapshot originals"
        clioWorker -> providers "Fetches historical observations and original files" "HTTP"
        clioWorker -> clioDb "Writes and prepares observations" "SQL"
        clioWorker -> archive "Writes original files"
        clioHttp -> clioDb "Reads stored observations and receipts" "SQL"
        clioHttp -> archive "Reads catalog and serves original files"
        prophetCron -> clioHttp "Reads observations and downloads originals" "HTTP"
        prophetCron -> models "Loads configured model bundles"
        prophetCron -> prophetDb "Stores snapshots, releases and verification" "SQL"
        prophetHttp -> prophetDb "Reads stored releases and verification" "SQL"
        intelligenceHttp -> prophetHttp "Reads published density and CME releases" "HTTP"
        intelligenceHttp -> intelligenceDb "Stores and reads spacecraft, assessments, inputs and events" "SQL"
        intelligenceWorker -> prophetHttp "Polls published forecast releases" "HTTP"
        intelligenceWorker -> intelligenceDb "Stores assessments, inputs and events" "SQL"
    }
    views {
        systemContext argus "context" {
            include *
            autoLayout lr
        }
        container argus "containers" {
            include *
            autoLayout tb
        }
        styles {
            element "Element" {
                color #172554
                background #eff6ff
            }
            element "Person" {
                shape Person
            }
            element "Database" {
                shape Cylinder
                background #dbeafe
            }
            element "Storage" {
                shape Folder
                background #fef3c7
            }
        }
    }
}

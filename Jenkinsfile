// Production CI/CD Pipeline for Spatial Twin Platform (Windows & Linux Jenkins Agents)
pipeline {
    agent any

    options {
        timestamps()
        timeout(time: 20, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '15'))
        disableConcurrentBuilds()
    }

    environment {
        CI = 'true'
        PYTHONUTF8 = '1'
        REPORTS_DIR = 'reports'
    }

    stages {
        stage('1. Environment Check') {
            steps {
                script {
                    runCmd('node --version')
                    runCmd('npm --version')
                    runCmd('python --version')
                    runCmd('mkdir reports || true')
                }
            }
        }

        stage('2. Asset & Graph Integrity Tests') {
            steps {
                script {
                    runCmd('python -m pytest tests/test_assets_and_graphs.py -v --junitxml=reports/junit-assets.xml')
                }
            }
        }

        stage('3. Backend API & Router Tests') {
            steps {
                script {
                    runCmd('python -m pytest tests/test_backend_api.py -v --junitxml=reports/junit-api.xml')
                }
            }
        }

        stage('4. Frontend Production Build') {
            steps {
                dir('digital-twin-web') {
                    script {
                        runCmd('npm ci')
                        runCmd('npm run build')
                    }
                }
            }
        }

        stage('5. Playwright WebGL2 E2E Smoke Test') {
            steps {
                script {
                    runCmd('python -m pytest tests/test_e2e_browser.py -v --junitxml=reports/junit-e2e.xml')
                }
            }
        }

        stage('6. Package Release Artifacts') {
            steps {
                archiveArtifacts artifacts: 'digital-twin-web/dist/**, experiments/BENCHMARK_SUMMARY.md', fingerprint: true
            }
        }
    }

    post {
        always {
            junit allowEmptyResults: true, testResults: 'reports/junit-*.xml'
        }
        success {
            echo 'BUILD GREEN — All asset integrity, backend API, Vite production build, and Playwright WebGL2 E2E tests passed.'
        }
        failure {
            echo 'BUILD FAILED — Check JUnit reports and stage logs before releasing.'
        }
    }
}

def runCmd(String command) {
    if (isUnix()) {
        sh command
    } else {
        bat command.replace('mkdir reports || true', 'if not exist reports mkdir reports')
    }
}
